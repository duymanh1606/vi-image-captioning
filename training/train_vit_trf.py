"""Huấn luyện / đánh giá mô hình CLIP ViT + Transformer decoder (T12, T14).

Dữ liệu: thư mục merged_clean do 02_prepare_data.ipynb tạo ra
    <data_dir>/captions_{train,val,test}.json   (định dạng COCO)
    <data_dir>/images/*.jpg
    <data_dir>/vocab.json                       (python model/tokenizer.py; thiếu thì tự tạo từ train)

Giai đoạn 1 (đóng băng encoder):
    python training/train_vit_trf.py --data_dir data/merged_clean --out_dir runs/vit_s1 --epochs 10
Giai đoạn 2 (mở 4 lớp cuối của ViT, lr encoder nhỏ):
    python training/train_vit_trf.py --data_dir data/merged_clean --out_dir runs/vit_s2 \
        --init runs/vit_s1/best.pt --unfreeze_last 4 --epochs 5 --lr 1e-4 --enc_lr 1e-5
Chấm trên test bằng beam search + xuất kết quả cho A:
    python training/train_vit_trf.py --data_dir data/merged_clean --out_dir runs/vit_s2 \
        --init runs/vit_s2/best.pt --eval_only --split test --beam 3
Bị ngắt giữa chừng (Colab): chạy lại đúng lệnh cũ, thêm --resume runs/vit_s1/last.pt
"""
import argparse
import json
import math
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from model.tokenizer import Vocab, tokenize
from model.vit_transformer import ViTTransformerCaptioner, build_transform


# ------------------------------------------------------------------ dữ liệu
class CocoCaptions(Dataset):
    """Mỗi phần tử là 1 ẢNH kèm tất cả caption của nó -> encoder chỉ chạy 1 lần cho ~5 caption."""

    def __init__(self, data_dir, split, vocab, transform, max_len=24, limit=0):
        d = json.load(open(Path(data_dir) / f"captions_{split}.json", encoding="utf-8"))
        caps = defaultdict(list)
        for a in d["annotations"]:
            caps[a["image_id"]].append(a["caption"])
        self.items = [(im["id"], Path(data_dir) / "images" / im["file_name"], caps[im["id"]])
                      for im in d["images"] if caps.get(im["id"])]
        if limit:
            self.items = self.items[:limit]
        self.refs = {iid: [metric_text(c) for c in cs] for iid, _, cs in self.items}   # câu tham chiếu gốc để chấm
        self.vocab, self.transform, self.max_len = vocab, transform, max_len

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        iid, path, caps = self.items[i]
        img = self.transform(Image.open(path).convert("RGB"))
        ids = [torch.tensor(self.vocab.encode(c, self.max_len)) for c in caps]
        return img, ids, iid


def collate(batch, pad_id=Vocab.PAD_ID):
    imgs = torch.stack([b[0] for b in batch])
    seqs, idx = [], []
    for i, (_, ids, _) in enumerate(batch):
        seqs += ids
        idx += [i] * len(ids)
    return imgs, pad_sequence(seqs, batch_first=True, padding_value=pad_id), torch.tensor(idx), [b[2] for b in batch]


# ------------------------------------------------------------------ chấm điểm
def metric_text(s):
    """Chuỗi để chấm BLEU/CIDEr: chữ thường, tách âm tiết, bỏ dấu câu."""
    return " ".join(t for t in tokenize(s) if re.match(r"\w", t))


def score(hyps, refs):
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    gts = {i: refs[i] for i in hyps}
    res = {i: [hyps[i]] for i in hyps}
    try:
        b, _ = Bleu(4).compute_score(gts, res, verbose=0)
    except TypeError:
        b, _ = Bleu(4).compute_score(gts, res)
    c, _ = Cider().compute_score(gts, res)
    return {"BLEU-1": round(b[0], 4), "BLEU-4": round(b[3], 4), "CIDEr": round(float(c), 4)}


@torch.no_grad()
def evaluate(model, loader, vocab, device, beam=1, max_len=24, rep_penalty=1.2, amp=False):
    model.eval()
    hyps, preds = {}, []
    for imgs, _, _, iids in loader:
        imgs = imgs.to(device)
        with torch.autocast("cuda", torch.float16, enabled=amp):
            if beam <= 1:
                outs = [vocab.decode(r) for r in model.greedy(imgs, Vocab.BOS_ID, Vocab.EOS_ID, max_len)]
            else:
                outs = [vocab.decode(model.beam_search(imgs[k:k + 1], Vocab.BOS_ID, Vocab.EOS_ID, beam, max_len,
                                                       rep_penalty=rep_penalty)[0][0]) for k in range(len(iids))]
        for iid, text in zip(iids, outs):
            hyps[iid] = metric_text(text)
            preds.append({"image_id": iid, "caption": text})
    return score(hyps, loader.dataset.refs), preds


# ------------------------------------------------------------------ huấn luyện
def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--encoder", default="openai/clip-vit-base-patch16", help="hoặc resnet50 (bản đối chứng CNN)")
    ap.add_argument("--init", help="checkpoint để khởi tạo (giai đoạn 2) hoặc để chấm (--eval_only)")
    ap.add_argument("--resume", help="last.pt để chạy tiếp khi bị ngắt")
    ap.add_argument("--vocab", help="mặc định <data_dir>/vocab.json")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=32, help="số ẢNH mỗi batch (~5 caption/ảnh)")
    ap.add_argument("--lr", type=float, default=3e-4, help="lr cho decoder")
    ap.add_argument("--enc_lr", type=float, default=1e-5, help="lr cho các lớp encoder được mở")
    ap.add_argument("--unfreeze_last", type=int, default=0, help="số khối cuối của encoder được huấn luyện")
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--label_smoothing", type=float, default=0.1)
    ap.add_argument("--d_model", type=int, default=512)
    ap.add_argument("--n_layers", type=int, default=4)
    ap.add_argument("--max_len", type=int, default=24, help="độ dài tối đa caption, tính cả <bos>/<eos>")
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--split", default="val", help="split dùng để chấm")
    ap.add_argument("--beam", type=int, default=1, help="1 = greedy (nhanh, dùng khi train); 3 = beam search")
    ap.add_argument("--rep_penalty", type=float, default=1.2)
    ap.add_argument("--limit", type=int, default=0, help="chỉ lấy N ảnh mỗi split (chạy thử)")
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main():
    a = get_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda" and not a.no_amp
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # --- mô hình + vocab
    src = a.resume or a.init
    if src:
        model, ckpt = ViTTransformerCaptioner.load(src)
        vocab = Vocab(ckpt["vocab"])
        print(f"Nạp {src} (epoch {ckpt.get('epoch')}, {ckpt.get('metrics')})")
    else:
        vpath = Path(a.vocab or Path(a.data_dir) / "vocab.json")
        if vpath.exists():
            vocab = Vocab.load(vpath)
        else:
            train = json.load(open(Path(a.data_dir) / "captions_train.json", encoding="utf-8"))
            vocab = Vocab.build([x["caption"] for x in train["annotations"]])
            vocab.save(out / "vocab.json")
            print("Chưa có vocab.json -> tạo từ train, lưu ở", out / "vocab.json")
        model = ViTTransformerCaptioner(len(vocab), a.encoder, d_model=a.d_model, n_layers=a.n_layers,
                                        n_heads=a.d_model // 64, ff_dim=4 * a.d_model, max_len=32)
    enc_name = model.config["encoder_name"]
    model.to(device)
    print(f"vocab {len(vocab)} | encoder {enc_name} | thiết bị {device} | amp {amp}")

    mk = lambda split, train: CocoCaptions(a.data_dir, split, vocab, build_transform(enc_name, train), a.max_len, a.limit)
    loader = lambda ds, shuffle: DataLoader(ds, a.batch_size, shuffle=shuffle, num_workers=a.num_workers,
                                            collate_fn=collate, pin_memory=device == "cuda", drop_last=shuffle)

    if a.eval_only:
        metrics, preds = evaluate(model, loader(mk(a.split, False), False), vocab, device, a.beam, a.max_len,
                                  a.rep_penalty, amp)
        tag = f"{a.split}_beam{a.beam}"
        json.dump(preds, open(out / f"pred_{tag}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        json.dump(metrics, open(out / f"metrics_{tag}.json", "w"), indent=2)
        print(tag, metrics, "->", out / f"pred_{tag}.json")
        return

    train_dl = loader(mk("train", True), True)
    val_dl = loader(mk("val", False), False)

    # --- tối ưu: decoder lr lớn, encoder (nếu mở) lr nhỏ
    model.set_trainable_encoder(a.unfreeze_last)
    dec_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
    groups = [{"params": dec_params, "lr": a.lr}] + ([{"params": enc_params, "lr": a.enc_lr}] if enc_params else [])
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    total = a.epochs * len(train_dl)
    warm = min(a.warmup, max(1, total // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    n_train = sum(p.numel() for g in groups for p in g["params"])
    print(f"{len(train_dl.dataset)} ảnh train, {len(train_dl)} bước/epoch, {n_train / 1e6:.1f}M tham số được học")

    start, best = 0, -1.0
    if a.resume:
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start, best = ckpt["epoch"] + 1, ckpt.get("best", -1.0)

    for epoch in range(start, a.epochs):
        model.train()
        t0, run = time.time(), 0.0
        for step, (imgs, ids, idx, _) in enumerate(train_dl, 1):
            imgs, ids, idx = imgs.to(device, non_blocking=True), ids.to(device), idx.to(device)
            with torch.autocast("cuda", torch.float16, enabled=amp):
                logits = model(imgs, ids, idx)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), ids[:, 1:].reshape(-1),
                                       ignore_index=Vocab.PAD_ID, label_smoothing=a.label_smoothing)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss.item()
            if step % 50 == 0 or step == len(train_dl):
                print(f"epoch {epoch + 1} bước {step}/{len(train_dl)} loss {run / step:.3f} "
                      f"lr {sched.get_last_lr()[0]:.2e} ({time.time() - t0:.0f}s)", flush=True)

        metrics, preds = evaluate(model, val_dl, vocab, device, 1, a.max_len, amp=amp)
        metrics["train_loss"] = round(run / len(train_dl), 4)
        print(f"== epoch {epoch + 1} val {metrics} | ví dụ: {preds[0]['caption']}", flush=True)
        with open(out / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"epoch": epoch + 1, **metrics}, ensure_ascii=False) + "\n")

        if metrics["CIDEr"] > best:
            best = metrics["CIDEr"]
            model.save(out / "best.pt", vocab=vocab.itos, epoch=epoch, metrics=metrics)
            print(f"   -> best.pt (CIDEr {best})")
        model.save(out / "last.pt", vocab=vocab.itos, epoch=epoch, metrics=metrics, best=best,
                   optimizer=opt.state_dict(), scheduler=sched.state_dict(), scaler=scaler.state_dict())
    print("Xong. CIDEr val tốt nhất:", best)


if __name__ == "__main__":
    main()
