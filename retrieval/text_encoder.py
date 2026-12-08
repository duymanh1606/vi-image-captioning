import re
import unicodedata
import zlib

import numpy as np

from retrieval import settings

DEFAULT_TEXT_ENCODER = settings.section("retrieval").get("text_encoder") or "BAAI/bge-m3"
PREFIX = {f"intfloat/multilingual-e5-{s}": "query: " for s in ("small", "base", "large")}
HASH_DIM = 512


def normalize(text):
    # Chuẩn hoá chuỗi về Unicode NFC, chữ thường và dọn khoảng trắng quanh dấu câu
    t = unicodedata.normalize("NFC", str(text)).lower()
    t = re.sub(r"\s+([.,!?;:])", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


def hash_embed(texts, dim=HASH_DIM):
    # Tạo vector giả lập bằng cách băm từ và 3-gram ký tự vào vector dim chiều chuẩn hoá L2
    out = np.zeros((len(texts), dim), np.float32)
    for i, t in enumerate(texts):
        grams = t.split() + [t[j:j + 3] for j in range(len(t) - 2)]
        for g in grams:
            out[i, zlib.crc32(g.encode()) % dim] += 1
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


class TextEncoder:
    def __init__(self, name=DEFAULT_TEXT_ENCODER, device=None, batch_size=64):
        # Nạp SentenceTransformer (hoặc chế độ hash để test offline) và tự đo số chiều vector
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
        # Chuẩn hoá danh sách văn bản và nhúng thành mảng float32 đã chuẩn hoá L2
        texts = [self.prefix + normalize(t) for t in texts]
        if self.model is None:
            return hash_embed(texts)
        v = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(v, dtype=np.float32)
