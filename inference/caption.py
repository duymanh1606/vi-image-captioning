"""caption() theo interface CaptionModel (T01, T14) cho MỌI mô hình: kiến trúc tự đọc từ checkpoint.

    python -m inference.caption --ckpt storage/models/checkpoints/vit_s2/best.pt anh.jpg
    python -m inference.caption --ckpt storage/models/checkpoints/cnn_lstm/best.pt anh.jpg thu_muc_anh/ --mode detailed --n 3

Trong code:
    m = CaptionModel("storage/models/checkpoints/vit_s2/best.pt")
    m.caption(PIL.Image.open("anh.jpg"), length_mode="short", num_candidates=1)  # -> dict JSON mục 2
"""
import argparse
import json
import time
import uuid
from pathlib import Path

import torch
from PIL import Image

from inference.postprocess import postprocess
from model.encoders import build_transform
from model.factory import load_captioner, model_version
from model.tokenizer import Vocab

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Ngắn: ưu tiên câu gọn; Chi tiết: bắt câu dài hơn (BR-06).
# Dữ liệu train chỉ có câu ~12 âm tiết nên "Chi tiết" chỉ dài hơn ở mức vừa phải.
LENGTH_MODES = {
    "short": {"max_len": 18, "min_len": 1, "length_alpha": 0.5},
    "detailed": {"max_len": 24, "min_len": 10, "length_alpha": 1.2},
}
# từ chức năng hay lặp hợp lệ ("một người ... một quả bóng") -> không bị phạt lặp
NO_PENALTY_WORDS = [".", ",", "một", "và", "của", "trên", "đang", "với", "ở", "trong", "những", "các", "người", "con",
                    "chiếc", "cái"]


class CaptionModel:
    def __init__(self, ckpt_path, device=None, version=None, beam_size=3, rep_penalty=1.2):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, ckpt = load_captioner(ckpt_path)
        self.model.to(self.device).eval()
        self.vocab = Vocab(ckpt["vocab"])
        enc = self.model.config["encoder_name"]
        self.version = version or ckpt.get("version") or model_version(ckpt.get("arch", "vit_trf"), enc)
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
        caps, low = self._decode(image, length_mode, max(self.beam_size, num_candidates))
        return {
            "request_id": uuid.uuid4().hex,
            "model_version": self.version,
            "captions": caps[:num_candidates],
            "low_confidence": low,
            "latency_ms": round((time.perf_counter() - t0) * 1000),
        }


    def _decode(self, image, length_mode, k):
        """Beam k, trả k câu (đã hậu xử lý, tốt nhất trước) + cờ tin cậy thấp."""
        x = self.transform(image.convert("RGB"))[None].to(self.device)
        outs = self.model.beam_search(x, Vocab.BOS_ID, Vocab.EOS_ID, beam_size=k, num_return=k,
                                      rep_penalty=self.rep_penalty, no_penalty_ids=self.no_penalty_ids,
                                      end_ids=self.end_ids,
                                      **LENGTH_MODES[length_mode])
        # chỉ giữ câu đầu tiên (dữ liệu train toàn câu đơn)
        raw = [{"text": self.vocab.decode(ids).split(". ")[0], "confidence": conf} for ids, _, conf in outs]
        return postprocess(raw)

    @torch.no_grad()
    def captions(self, image, length_mode="short", n=5):
        """n-best khác nhau cho tìm kiếm (retrieval.caption_corpus --n_captions): câu đầu = đúng caption() với
        beam_size đã chọn (caption ứng dụng hiển thị), các câu sau lấy từ beam max(beam_size, 2n) (beam rộng hơn -> nhiều câu khác nhau hơn), bỏ câu trùng."""
        first, _ = self._decode(image, length_mode, self.beam_size)
        texts = [c["text"] for c in first[:1]]
        if n > 1:
            more, _ = self._decode(image, length_mode, max(self.beam_size, 2 * n))
            for c in more:
                if len(texts) >= n:
                    break
                if c["text"].lower() not in {t.lower() for t in texts}:
                    texts.append(c["text"])
        return texts


# tên cũ, giữ để code đang gọi không bị lỗi
ViTTransformerCaptionModel = CaptionModel


def iter_images(paths):
    for p in map(Path, paths):
        if p.is_dir():
            yield from sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        else:
            yield p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+", help="file ảnh hoặc thư mục ảnh")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mode", default="short", choices=list(LENGTH_MODES))
    ap.add_argument("--n", type=int, default=1, choices=[1, 3])
    ap.add_argument("--out", help="ghi toàn bộ kết quả ra file JSON")
    a = ap.parse_args()
    m = CaptionModel(a.ckpt)
    results = {}
    for p in iter_images(a.images):
        results[str(p)] = r = m.caption(Image.open(p), a.mode, a.n)
        print(p, json.dumps(r, ensure_ascii=False, indent=1))
    if a.out:
        json.dump(results, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("->", a.out)


if __name__ == "__main__":
    main()
