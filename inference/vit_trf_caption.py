"""caption() của mô hình chính theo interface CaptionModel (T01, T14).

    python inference/vit_trf_caption.py --ckpt runs/vit_s2/best.pt anh.jpg
    python inference/vit_trf_caption.py --ckpt runs/vit_s2/best.pt anh.jpg --mode detailed --n 3

Trong code:
    m = ViTTransformerCaptionModel("runs/vit_s2/best.pt")
    m.caption(PIL.Image.open("anh.jpg"), length_mode="short", num_candidates=1)  # -> dict JSON mục 2
"""
import argparse
import json
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from PIL import Image

from inference.postprocess import postprocess
from model.tokenizer import Vocab
from model.vit_transformer import ViTTransformerCaptioner, build_transform

# Ngắn: ưu tiên câu gọn; Chi tiết: bắt câu dài hơn (BR-06).
# Dữ liệu train chỉ có câu ~12 âm tiết nên "Chi tiết" chỉ dài hơn ở mức vừa phải.
LENGTH_MODES = {
    "short": {"max_len": 18, "min_len": 1, "length_alpha": 0.5},
    "detailed": {"max_len": 24, "min_len": 10, "length_alpha": 1.2},
}
# từ chức năng hay lặp hợp lệ ("một người ... một quả bóng") -> không bị phạt lặp
NO_PENALTY_WORDS = [".", ",", "một", "và", "của", "trên", "đang", "với", "ở", "trong", "những", "các", "người", "con",
                    "chiếc", "cái"]


class ViTTransformerCaptionModel:
    def __init__(self, ckpt_path, device=None, version=None, beam_size=3, rep_penalty=1.2):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, ckpt = ViTTransformerCaptioner.load(ckpt_path)
        self.model.to(self.device).eval()
        self.vocab = Vocab(ckpt["vocab"])
        enc = self.model.config["encoder_name"]
        self.version = version or ckpt.get("version") or ("cnn-trf-v1" if enc.startswith("resnet") else "vit-trf-v1")
        self.transform = build_transform(enc, train=False)
        self.beam_size, self.rep_penalty = beam_size, rep_penalty
        self.no_penalty_ids = [self.vocab.stoi[w] for w in NO_PENALTY_WORDS if w in self.vocab.stoi]
        self.end_ids = [self.vocab.stoi["."]] if "." in self.vocab.stoi else []

    @torch.no_grad()
    def caption(self, image, length_mode="short", num_candidates=1):
        t0 = time.perf_counter()
        if length_mode not in LENGTH_MODES:
            raise ValueError(f"length_mode phải là {list(LENGTH_MODES)}")
        if num_candidates not in (1, 3):
            raise ValueError("num_candidates phải là 1 hoặc 3")
        x = self.transform(image.convert("RGB"))[None].to(self.device)
        k = max(self.beam_size, num_candidates)
        outs = self.model.beam_search(x, Vocab.BOS_ID, Vocab.EOS_ID, beam_size=k, num_return=k,
                                      rep_penalty=self.rep_penalty, no_penalty_ids=self.no_penalty_ids,
                                      end_ids=self.end_ids,
                                      **LENGTH_MODES[length_mode])
        # chỉ giữ câu đầu tiên (dữ liệu train toàn câu đơn)
        raw = [{"text": self.vocab.decode(ids).split(". ")[0], "confidence": conf} for ids, _, conf in outs]
        caps, low = postprocess(raw)
        return {
            "request_id": uuid.uuid4().hex,
            "model_version": self.version,
            "captions": caps[:num_candidates],
            "low_confidence": low,
            "latency_ms": round((time.perf_counter() - t0) * 1000),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mode", default="short", choices=list(LENGTH_MODES))
    ap.add_argument("--n", type=int, default=1, choices=[1, 3])
    a = ap.parse_args()
    m = ViTTransformerCaptionModel(a.ckpt)
    for p in a.images:
        print(p, json.dumps(m.caption(Image.open(p), a.mode, a.n), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
