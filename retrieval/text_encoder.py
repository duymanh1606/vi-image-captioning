"""Text encoder (adapter tạm của B) dùng chung cho caption lúc nạp và câu truy vấn lúc tìm -> cùng không gian, cùng chiều.

Code khác KHÔNG gọi thẳng file này mà đi qua cổng retrieval.ports.get_text_encoder(name)
(nạp lười, mỗi tên 1 lần; tự chuyển sang tầng model của A khi có model.registry).

    enc = TextEncoder("BAAI/bge-m3")
    enc.encode(["một con chó trên bãi biển"])   # -> np.float32 (n, enc.dim), đã chuẩn hoá L2

Tên encoder:
    "BAAI/bge-m3"                     mặc định, đa ngữ mạnh, 1024 chiều (~2.3 GB tải về)
    "intfloat/multilingual-e5-base"   nhẹ hơn (768 chiều), hợp khi chỉ có CPU
    tên khác trên HuggingFace         bất kỳ model sentence-transformers nào
    "hash"                            không tải gì: n-gram ký tự băm vào 512 chiều. Dùng chạy thử offline
                                      và làm baseline "khớp mặt chữ" khi so sánh.
"""
import re
import unicodedata
import zlib

import numpy as np

from retrieval import settings

DEFAULT_TEXT_ENCODER = settings.section("retrieval").get("text_encoder") or "BAAI/bge-m3"   # config/app.yaml
# e5 bắt buộc có tiền tố; caption và truy vấn đều là câu ngắn (so khớp đối xứng) -> "query: " cho cả hai phía
PREFIX = {f"intfloat/multilingual-e5-{s}": "query: " for s in ("small", "base", "large")}
HASH_DIM = 512


def normalize(text):
    """NFC (chữ gõ kiểu tổ hợp dấu vẫn khớp), chữ thường, gộp khoảng trắng, bỏ khoảng trắng trước dấu câu.
    Caption của các mô hình khác nhau về hoa/thường và cách đặt dấu câu ("trên sông ." / "Trên sông.")."""
    t = unicodedata.normalize("NFC", str(text)).lower()
    t = re.sub(r"\s+([.,!?;:])", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


def hash_embed(texts, dim=HASH_DIM):
    out = np.zeros((len(texts), dim), np.float32)
    for i, t in enumerate(texts):
        grams = t.split() + [t[j:j + 3] for j in range(len(t) - 2)]
        for g in grams:
            out[i, zlib.crc32(g.encode()) % dim] += 1      # crc32: cố định giữa các lần chạy (khác hash() của Python)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


class TextEncoder:
    def __init__(self, name=DEFAULT_TEXT_ENCODER, device=None, batch_size=64):
        self.name, self.batch_size = name, batch_size
        self.prefix = PREFIX.get(name, "")
        self.model = None
        if name != "hash":
            import torch
            from sentence_transformers import SentenceTransformer
            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.model = SentenceTransformer(name, device=self.device)
        else:
            self.device = "cpu"
        self.dim = self.encode(["x"]).shape[1]

    def encode(self, texts):
        texts = [self.prefix + normalize(t) for t in texts]
        if self.model is None:
            return hash_embed(texts)
        v = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(v, dtype=np.float32)
