"""Chuyển checkpoint CNN + LSTM do B train (định dạng riêng) sang định dạng chung của repo.

    python -m model.convert_cnn_lstm      # storage/models/sources/best_model_cnn_lstm.zip -> storage/models/checkpoints/cnn_lstm/best.pt

Checkpoint của B chỉ có {"encoder_state_dict", "decoder_state_dict", "optimizer_state_dict"}: không có "arch",
"config", và KHÔNG kèm vocab. Kiến trúc trùng CNNLSTMCaptioner (ResNet-101, enc 512, embed 256, LSTM 512), chỉ khác
tên khoá:  encoder.resnet.* -> encoder.*,  encoder.project.* -> proj.0.*  (decoder giữ nguyên tên).

Vocab của B được dựng lại từ dữ liệu train (B không dùng vocab.json chung của nhóm):
    <pad> <bos> <eos> <unk> + các âm tiết có tần suất >= 5 trong captions_train.json, theo THỨ TỰ XUẤT HIỆN ĐẦU TIÊN
    (tách âm tiết bằng model.tokenizer.tokenize). Embedding của B cấp phát 10000 hàng nhưng chỉ ~1190 hàng được dùng.
Kiểm chứng: các hàng embedding có trạng thái Adam khác 0 trùng đúng với các id xuất hiện ở đầu vào decoder
(trừ <pad>, <eos>), và greedy trên val cho CIDEr ~1.06; vocab sai (vd sắp xếp alphabet) cho CIDEr ~0.
Phần hàng thừa (id >= len(vocab)) của embedding / fc được cắt bỏ: kết quả giải mã không đổi.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from model.cnn_lstm import CNNLSTMCaptioner
from model.factory import model_version
from model.tokenizer import Vocab, tokenize
from retrieval import paths

MIN_FREQ = 5


def rebuild_vocab(data_dir, min_freq=MIN_FREQ):
    anns = json.load(open(Path(data_dir) / "captions_train.json", encoding="utf-8"))["annotations"]
    toks = [tokenize(a["caption"]) for a in anns]
    cnt = Counter(t for ts in toks for t in ts)
    words = [t for t in dict.fromkeys(t for ts in toks for t in ts) if cnt[t] >= min_freq]
    return Vocab([Vocab.PAD, Vocab.BOS, Vocab.EOS, Vocab.UNK] + words)


def convert(src, data_dir):
    raw = torch.load(src, map_location="cpu", weights_only=True)
    sd = {}
    for k, v in raw["encoder_state_dict"].items():
        sd[k.replace("resnet.", "encoder.", 1) if k.startswith("resnet.") else k.replace("project.", "proj.0.", 1)] = v
    sd.update(raw["decoder_state_dict"])

    vocab = rebuild_vocab(data_dir)
    n = len(vocab)
    for k in ["embedding.weight", "fc.weight", "fc.bias"]:
        sd[k] = sd[k][:n]

    # kiểm tra: id lớn nhất mà B từng dùng ở đầu vào phải nằm trong vocab dựng lại
    opt = raw.get("optimizer_state_dict", {}).get("state", {})
    for s in opt.values():
        if s["exp_avg_sq"].shape == raw["decoder_state_dict"]["embedding.weight"].shape:
            used = (s["exp_avg_sq"].abs().sum(1) > 0).nonzero().flatten()
            if int(used.max()) >= n:
                raise ValueError(f"checkpoint dùng id {int(used.max())} >= {n}: vocab dựng lại không khớp")
            break

    emb_dim = sd["embedding.weight"].shape[1]
    model = CNNLSTMCaptioner(n, encoder_name="resnet101", enc_dim=sd["proj.0.weight"].shape[0], embed_dim=emb_dim,
                             decoder_dim=sd["init_h.weight"].shape[0],
                             attention_dim=sd["attention.full_att.weight"].shape[1], pretrained=False)
    model.load_state_dict(sd, strict=True)
    return model, vocab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="?", default=str(Path(paths.SOURCES, "best_model_cnn_lstm.zip")), help="checkpoint gốc của B")
    ap.add_argument("--data_dir", default=paths.DATA_DIR)
    ap.add_argument("--out", default=str(Path(paths.CHECKPOINTS, "cnn_lstm", "best.pt")))
    a = ap.parse_args()
    model, vocab = convert(a.src, a.data_dir)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    model.save(a.out, vocab=vocab.itos, version=model_version("cnn_lstm", "resnet101"), source=str(a.src))
    print(f"vocab {len(vocab)} -> {a.out}")


if __name__ == "__main__":
    main()
