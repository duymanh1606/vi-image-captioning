"""Reranker: chấm lại top ứng viên của tìm vector bằng cross-encoder (đọc câu truy vấn và caption CÙNG lúc).

Tìm vector (bi-encoder) nhúng câu truy vấn và caption riêng rẽ -> nhanh nhưng bỏ sót chi tiết (số lượng, màu, quan hệ
"người cầm ô" vs "ô cạnh người"). Cross-encoder chậm hơn nhiều nên chỉ chạy trên top rerank_top ứng viên.

    rr = Reranker("BAAI/bge-reranker-v2-m3")
    rr.score("hai con chó trên bãi biển", ["Hai con chó chạy trên cát.", "Một con mèo."])   # -> np.float32 (2,)

Tên reranker:
    "BAAI/bge-reranker-v2-m3"   mặc định, đa ngữ (có tiếng Việt), ~2.3 GB, điểm sigmoid trong (0, 1)
    tên khác trên HuggingFace   bất kỳ CrossEncoder nào của sentence-transformers
    "hash"                      không tải gì: cosine n-gram ký tự (retrieval.text_encoder.hash_embed), cho test offline
Code khác đi qua cổng retrieval.ports.get_reranker(name).
"""
import numpy as np

from retrieval import settings
from retrieval.text_encoder import hash_embed, normalize

DEFAULT_RERANKER = settings.section("retrieval").get("reranker") or "BAAI/bge-reranker-v2-m3"   # config/app.yaml


class Reranker:
    def __init__(self, name=DEFAULT_RERANKER, device=None, batch_size=64, max_length=128):
        self.name, self.batch_size = name, batch_size
        self.model = None
        if name != "hash":
            import torch
            from sentence_transformers import CrossEncoder
            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.model = CrossEncoder(name, device=self.device, max_length=max_length)
            if self.device == "cuda":
                self.model.model.half()                 # fp16: nhanh gấp ~2 trên GPU, thứ hạng không đổi đáng kể
        else:
            self.device = "cpu"

    def score(self, query, texts):
        q, texts = normalize(query), [normalize(t) for t in texts]
        if not texts:
            return np.zeros(0, np.float32)
        if self.model is None:
            v = hash_embed([q] + texts)
            return (v[1:] @ v[0]).astype(np.float32)
        s = self.model.predict([(q, t) for t in texts], batch_size=self.batch_size, show_progress_bar=False,
                               convert_to_numpy=True)
        return np.asarray(s, dtype=np.float32).reshape(-1)
