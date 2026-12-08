import numpy as np

from retrieval import settings
from retrieval.text_encoder import hash_embed, normalize

DEFAULT_RERANKER = settings.section("retrieval").get("reranker") or "BAAI/bge-reranker-v2-m3"


class Reranker:
    def __init__(self, name=DEFAULT_RERANKER, device=None, batch_size=64, max_length=128):
        # Nạp CrossEncoder để chấm lại độ khớp (dùng half precision trên CUDA, hoặc hash khi offline)
        self.name, self.batch_size = name, batch_size
        self.model = None
        if name != "hash":
            import torch
            from sentence_transformers import CrossEncoder
            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.model = CrossEncoder(name, device=self.device, max_length=max_length)
            if self.device == "cuda":
                self.model.model.half()
        else:
            self.device = "cpu"

    def score(self, query, texts):
        # Tính mảng điểm tương đồng giữa một câu truy vấn và danh sách các caption ứng viên
        q, texts = normalize(query), [normalize(t) for t in texts]
        if not texts:
            return np.zeros(0, np.float32)
        if self.model is None:
            v = hash_embed([q] + texts)
            return (v[1:] @ v[0]).astype(np.float32)
        s = self.model.predict([(q, t) for t in texts], batch_size=self.batch_size, show_progress_bar=False,
                               convert_to_numpy=True)
        return np.asarray(s, dtype=np.float32).reshape(-1)
