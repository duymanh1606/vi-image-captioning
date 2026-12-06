"""Cổng mô hình: hợp đồng giữa tầng chỉ mục & truy hồi (B) và tầng model (A).

Mọi code của B chỉ gọi 2 hàm này, không import thẳng code mô hình:

    get_captioner(code, **overrides) -> Captioner
        .code                         mã model: cnn_lstm / vit_trf / cnn_trf / qwen ...
        .caption(image_path) -> str   1 câu tiếng Việt cho 1 ảnh ("" nếu không sinh được)

        .captions(image_path, n)      TUỲ CHỌN: n-best khác nhau, câu đầu = caption() (cho --n_captions)
                                      không có thì dùng [caption()] -> mô hình đó chỉ có 1 câu / ảnh

    get_text_encoder(name) -> TextEncoder
        .name                         tên encoder, ghi vào tên collection (vd "BAAI/bge-m3")
        .dim                          số chiều vector
        .encode(list[str]) -> np.ndarray float32 (n, dim), mỗi hàng chuẩn hoá L2, kết quả cố định giữa các lần gọi

    get_reranker(name) -> Reranker      xếp lại top ứng viên lúc tìm (cross-encoder, xem retrieval/reranker.py)
        .name
        .score(query, list[str]) -> np.ndarray float32 (n,), càng cao càng khớp

Ai cung cấp (provider), tự chọn lúc chạy:
    1. Tầng model của A: module `model.registry` có 2 hàm cùng tên, cùng chữ ký ở trên -> dùng luôn, B không sửa gì.
       (đổi tên module bằng biến môi trường VIC_MODEL_PROVIDER=<module>)
    2. Chưa có module đó -> adapter tạm của B, chạy bằng code sẵn có của repo:
       inference.caption.CaptionModel (cần ckpt=...), inference.qwen_caption.QwenCaptioner (cần qwen=...),
       sentence-transformers / "hash" cho text encoder và reranker.
       Ép dùng adapter tạm: VIC_MODEL_PROVIDER=builtin

Kiểm tra một provider có khớp cổng không (A chạy lệnh này trước khi bàn giao):
    python -m retrieval.ports                                             # đang dùng provider nào
    python -m retrieval.ports --check --text_encoder hash
    python -m retrieval.ports --check --text_encoder BAAI/bge-m3 --captioner vit_trf --ckpt storage/models/checkpoints/vit_s2/best.pt
"""
import argparse
import importlib
import os
from functools import lru_cache
from pathlib import Path
from typing import Protocol

import numpy as np

from retrieval import utf8_stdio
from retrieval.paths import DATA_DIR

DEFAULT_PROVIDER = "model.registry"


class Captioner(Protocol):
    code: str

    def caption(self, image_path) -> str: ...


class TextEncoder(Protocol):
    name: str
    dim: int

    def encode(self, texts: list) -> np.ndarray: ...


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: list) -> np.ndarray: ...


# ---------------- adapter tạm của B (dùng code sẵn có trong repo) ----------------
class RepoCaptioner:
    """cnn_lstm / vit_trf / cnn_trf: đúng caption() mà API dùng (beam 3, chế độ short, hậu xử lý)."""

    def __init__(self, code, ckpt, beam=3, mode="short", rep_penalty=1.2):
        from inference.caption import CaptionModel
        self.code, self.mode = code, mode
        self.model = CaptionModel(ckpt, beam_size=beam, rep_penalty=rep_penalty)

    def caption(self, image_path):
        from PIL import Image
        caps = self.model.caption(Image.open(image_path), self.mode, 1)["captions"]
        return caps[0]["text"] if caps else ""

    def captions(self, image_path, n):
        from PIL import Image
        return self.model.captions(Image.open(image_path), self.mode, n)


class QwenAdapter:
    def __init__(self, code, model, lora=None, load_in_4bit=False):
        from inference.qwen_caption import QwenCaptioner
        self.code = code
        self.model = QwenCaptioner(model, lora, load_in_4bit)

    def caption(self, image_path):
        return self.model.caption(image_path)


def builtin_captioner(code, ckpt=None, qwen=None, lora=None, load_in_4bit=False, beam=3, mode="short", rep_penalty=1.2,
                      **_):
    if qwen:
        return QwenAdapter(code, qwen, lora, load_in_4bit)
    if ckpt:
        return RepoCaptioner(code, ckpt, beam, mode, rep_penalty)
    raise ValueError(f"{code}: adapter tạm cần ckpt=<checkpoint repo> hoặc qwen=<model Qwen> "
                     f"(hoặc tầng model của A có model.registry)")


def builtin_text_encoder(name):
    from retrieval.text_encoder import TextEncoder as STEncoder
    return STEncoder(name)


def builtin_reranker(name):
    from retrieval.reranker import Reranker as CrossReranker
    return CrossReranker(name)


def caption_many(captioner, image_path, n):
    """n-best của 1 ảnh; captioner không có .captions() (vd Qwen) -> [caption()]."""
    if n > 1 and hasattr(captioner, "captions"):
        return [t for t in captioner.captions(image_path, n) if t]
    text = captioner.caption(image_path)
    return [text] if text else []


# ---------------- chọn provider ----------------
@lru_cache(maxsize=None)
def provider():
    """Module của A nếu có, None nếu dùng adapter tạm. Lỗi BÊN TRONG module của A (thiếu thư viện...) không bị nuốt."""
    name = os.environ.get("VIC_MODEL_PROVIDER", DEFAULT_PROVIDER)
    if name == "builtin":
        return None
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as e:
        if name == e.name or name.startswith(f"{e.name}."):    # chính module provider chưa tồn tại
            return None
        raise


def provider_name():
    p = provider()
    return p.__name__ if p else "builtin (adapter tạm của B)"


def get_captioner(code, **overrides) -> Captioner:
    p = provider()
    return p.get_captioner(code, **overrides) if p else builtin_captioner(code, **overrides)


@lru_cache(maxsize=None)
def get_text_encoder(name) -> TextEncoder:
    """Nạp lười, mỗi tên chỉ nạp 1 lần trong process."""
    p = provider()
    return p.get_text_encoder(name) if p else builtin_text_encoder(name)


@lru_cache(maxsize=None)
def get_reranker(name) -> Reranker:
    """Nạp lười, mỗi tên 1 lần. Provider của A không có get_reranker thì dùng adapter tạm."""
    p = provider()
    return p.get_reranker(name) if p and hasattr(p, "get_reranker") else builtin_reranker(name)


# ---------------- kiểm tra khớp cổng ----------------
def check_text_encoder(enc, name):
    a, b = "một con chó đang chạy trên bãi biển", "Hai người đàn ông đi xe máy trên phố."
    v = enc.encode([a, b])
    v1 = enc.encode([a])
    return [
        ("có .name là str, khớp tên đã gọi", isinstance(getattr(enc, "name", None), str) and enc.name == name),
        ("có .dim là int > 0", isinstance(getattr(enc, "dim", None), (int, np.integer)) and enc.dim > 0),
        ("encode trả np.ndarray float32", isinstance(v, np.ndarray) and v.dtype == np.float32),
        ("shape (n, dim)", isinstance(v, np.ndarray) and v.shape == (2, enc.dim)),
        ("mỗi vector chuẩn hoá L2", np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-3)),
        ("gọi lại cho cùng kết quả", np.allclose(enc.encode([a, b]), v, atol=1e-4)),
        ("không phụ thuộc cách chia lô", np.allclose(v1[0], v[0], atol=1e-3)),
        ("2 câu khác nhau -> 2 vector khác nhau", not np.allclose(v[0], v[1], atol=1e-3)),
    ]


def check_captioner(cap, code, image):
    text = cap.caption(image)
    return [
        ("có .code khớp mã model", getattr(cap, "code", None) == code),
        ("caption(đường dẫn ảnh) trả str", isinstance(text, str)),
        ("caption không rỗng", isinstance(text, str) and bool(text.strip())),
    ], text


def main():
    utf8_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="chạy bộ kiểm tra khớp cổng")
    ap.add_argument("--text_encoder", help="tên text encoder cần kiểm tra, vd hash / BAAI/bge-m3")
    ap.add_argument("--captioner", help="mã model cần kiểm tra, vd vit_trf")
    ap.add_argument("--ckpt", help="(adapter tạm) checkpoint repo")
    ap.add_argument("--qwen", help="(adapter tạm) model Qwen gốc")
    ap.add_argument("--lora")
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--image", help="ảnh để thử caption; mặc định ảnh đầu tiên trong <DATA_DIR>/images")
    a = ap.parse_args()

    print("provider:", provider_name())
    if not a.check:
        return
    results = []
    if a.text_encoder:
        results += [("text_encoder", n, ok) for n, ok in check_text_encoder(get_text_encoder(a.text_encoder),
                                                                            a.text_encoder)]
    if a.captioner:
        image = a.image or str(next(Path(DATA_DIR, "images").glob("*.jpg")))
        kw = {k: v for k, v in dict(ckpt=a.ckpt, qwen=a.qwen, lora=a.lora, load_in_4bit=a.load_in_4bit).items() if v}
        checks, text = check_captioner(get_captioner(a.captioner, **kw), a.captioner, image)
        print(f"caption({Path(image).name}) = {text!r}")
        results += [("captioner", n, ok) for n, ok in checks]
    if not results:
        ap.error("--check cần --text_encoder và/hoặc --captioner")
    for part, n, ok in results:
        print(f"  [{'OK ' if ok else 'LỖI'}] {part}: {n}")
    bad = sum(not ok for *_, ok in results)
    print("KHỚP CỔNG" if not bad else f"{bad} kiểm tra lỗi -> chưa khớp cổng")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
