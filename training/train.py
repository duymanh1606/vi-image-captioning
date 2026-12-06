"""Huấn luyện / đánh giá mọi mô hình captioning bằng một script (T12, T14). Chạy từ thư mục gốc repo.

--arch cnn_lstm  CNN + LSTM attention (baseline của B), encoder mặc định resnet101
--arch vit_trf   CLIP ViT + Transformer decoder (mô hình chính của C)
                 --encoder resnet101 -> bản đối chứng CNN + Transformer (cùng CNN với baseline)

Baseline CNN + LSTM:
    python -m training.train --arch cnn_lstm --data_dir storage/datasets/merged_clean --out_dir storage/models/checkpoints/cnn_lstm --epochs 15
ViT + Transformer, giai đoạn 1 (đóng băng encoder) rồi giai đoạn 2 (mở 4 lớp cuối, lr encoder nhỏ):
    python -m training.train --arch vit_trf --data_dir storage/datasets/merged_clean --out_dir storage/models/checkpoints/vit_s1 --epochs 15
    python -m training.train --arch vit_trf --data_dir storage/datasets/merged_clean --out_dir storage/models/checkpoints/vit_s2 \
        --init storage/models/checkpoints/vit_s1/best.pt --unfreeze_last 4 --epochs 5 --lr 1e-4 --enc_lr 1e-5 --warmup 200
Chấm trên test bằng beam search + xuất kết quả cho A (kiến trúc tự đọc từ checkpoint):
    python -m training.train --data_dir storage/datasets/merged_clean --out_dir storage/models/checkpoints/vit_s2 \
        --init storage/models/checkpoints/vit_s2/best.pt --eval_only --split test --beam 3
Bị ngắt giữa chừng (Colab): chạy lại đúng lệnh cũ, thêm --resume <out_dir>/last.pt

Bộ tham số dựng sẵn ở config/train/*.yaml (khoá = tên tham số, bỏ "--"); gõ thêm tham số trên dòng lệnh để ghi đè:
    python -m training.train --config config/train/vit_s2.yaml
    python -m training.train --config config/train/vit_s2.yaml --epochs 3 --out_dir /content/thu
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from evaluation.metrics import evaluate
from model.encoders import build_transform
from model.factory import ARCHS, DEFAULT_ENCODER, build_captioner, load_captioner, model_version
from model.tokenizer import Vocab
from training.data import CocoCaptions, collate, load_or_build_vocab


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="file YAML trong config/train/: giá trị mặc định cho các tham số bên dưới")
    ap.add_argument("--data_dir", help="bắt buộc (trên dòng lệnh hoặc trong --config)")
    ap.add_argument("--out_dir", help="bắt buộc (trên dòng lệnh hoặc trong --config)")
    ap.add_argument("--arch", default="vit_trf", choices=list(ARCHS), help="bỏ qua khi có --init/--resume")
    ap.add_argument("--encoder", help=f"mặc định theo arch: {DEFAULT_ENCODER}")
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
    ap.add_argument("--d_model", type=int, default=512, help="vit_trf: d_model; cnn_lstm: chiều memory + LSTM")
    ap.add_argument("--n_layers", type=int, default=4, help="vit_trf: số lớp decoder")
    ap.add_argument("--embed_dim", type=int, default=256, help="cnn_lstm: chiều word embedding")
    ap.add_argument("--att_dim", type=int, default=512, help="cnn_lstm: chiều attention")
    ap.add_argument("--alpha_c", type=float, default=1.0,
                    help="cnn_lstm: hệ số doubly stochastic attention (0 = tắt)")
    ap.add_argument("--max_len", type=int, default=24, help="độ dài tối đa caption, tính cả <bos>/<eos>")
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--split", default="val", help="split dùng để chấm")
    ap.add_argument("--beam", type=int, default=1, help="1 = greedy (nhanh, dùng khi train); 3 = beam search")
    ap.add_argument("--rep_penalty", type=float, default=1.2)
    ap.add_argument("--limit", type=int, default=0, help="chỉ lấy N ảnh mỗi split (chạy thử)")
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    cfg_path = ap.parse_known_args(argv)[0].config
    if cfg_path:
        from retrieval.settings import load_yaml
        cfg = load_yaml(cfg_path)
        known = {a.dest for a in ap._actions}
        if bad := sorted(set(cfg) - known):
            ap.error(f"{cfg_path}: khoá không phải tham số của training.train: {bad}")
        ap.set_defaults(**cfg)
    a = ap.parse_args(argv)
    for name in ("data_dir", "out_dir"):
        if not getattr(a, name):
            ap.error(f"thiếu --{name} (trên dòng lệnh hoặc trong --config)")
    return a


def new_model(a, vocab):
    enc = a.encoder or DEFAULT_ENCODER[a.arch]
    if a.arch == "cnn_lstm":
        return build_captioner("cnn_lstm", len(vocab), encoder_name=enc, enc_dim=a.d_model, embed_dim=a.embed_dim,
                               decoder_dim=a.d_model, attention_dim=a.att_dim)
    return build_captioner("vit_trf", len(vocab), encoder_name=enc, d_model=a.d_model, n_layers=a.n_layers,
                           n_heads=a.d_model // 64, ff_dim=4 * a.d_model, max_len=32)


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
        model, ckpt = load_captioner(src)
        vocab = Vocab(ckpt["vocab"])
        arch = ckpt.get("arch", "vit_trf")
        print(f"Nạp {src} ({arch}, epoch {ckpt.get('epoch')}, {ckpt.get('metrics')})")
    else:
        arch = a.arch
        vocab = load_or_build_vocab(a.data_dir, a.vocab, save_to=out / "vocab.json")
        model = new_model(a, vocab)
    enc_name = model.config["encoder_name"]
    version = model_version(arch, enc_name)
    model.to(device)
    print(f"{version} | arch {arch} | vocab {len(vocab)} | encoder {enc_name} | thiết bị {device} | amp {amp}")

    mk = lambda split, train: CocoCaptions(a.data_dir, split, vocab, build_transform(enc_name, train), a.max_len, a.limit)
    loader = lambda ds, shuffle: DataLoader(ds, a.batch_size, shuffle=shuffle, num_workers=a.num_workers,
                                            collate_fn=collate, pin_memory=device == "cuda", drop_last=shuffle)

    if a.eval_only:
        metrics, preds = evaluate(model, loader(mk(a.split, False), False), vocab, device, a.beam, a.max_len,
                                  a.rep_penalty, amp)
        tag = f"{a.split}_beam{a.beam}"
        json.dump(preds, open(out / f"pred_{tag}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        info = {"model_version": version, "arch": arch, "encoder": enc_name, "ckpt": str(src),
                "split": a.split, "beam": a.beam, "rep_penalty": a.rep_penalty}
        json.dump({**info, **metrics}, open(out / f"metrics_{tag}.json", "w"), indent=2)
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
    use_att_reg = arch == "cnn_lstm" and a.alpha_c > 0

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
                if use_att_reg:
                    logits, alphas = model(imgs, ids, idx, return_alphas=True)
                else:
                    logits = model(imgs, ids, idx)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), ids[:, 1:].reshape(-1),
                                       ignore_index=Vocab.PAD_ID, label_smoothing=a.label_smoothing)
                if use_att_reg:
                    # doubly stochastic attention: mỗi vùng ảnh được chú ý tổng cộng ~1 lần qua các bước thật
                    real = ids[:, 1:].ne(Vocab.PAD_ID).unsqueeze(2).float()
                    loss = loss + a.alpha_c * ((1.0 - (alphas.float() * real).sum(1)) ** 2).mean()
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
            model.save(out / "best.pt", vocab=vocab.itos, epoch=epoch, metrics=metrics, version=version)
            print(f"   -> best.pt (CIDEr {best})")
        model.save(out / "last.pt", vocab=vocab.itos, epoch=epoch, metrics=metrics, best=best, version=version,
                   optimizer=opt.state_dict(), scheduler=sched.state_dict(), scaler=scaler.state_dict())
    print("Xong. CIDEr val tốt nhất:", best)


if __name__ == "__main__":
    main()
