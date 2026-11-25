"""Hàm tìm kiếm cho tầng API (C): câu tiếng Việt + model M -> danh sách ảnh kèm điểm.

    from retrieval.search import Retriever
    r = Retriever("vector_db")                       # hoặc Retriever(url="http://localhost:6333")
    r.models()      # {"vit_trf": {"collection", "text_encoder", "dim", "count"}, ...}  -> cho dropdown chọn model
    r.search("hai con chó chạy trên bãi biển", model="vit_trf", k=10)
    # {"query", "model", "text_encoder", "k", "results": [{"rank", "image_id", "file_name", "score", "caption",
    #   "split", "source"}], "latency_ms": {"encode", "search", "total"}}

    python -m retrieval.search "một người đàn ông đi xe máy trên phố" --model vit_trf --k 5
    python -m retrieval.search --list

Ràng buộc then chốt được kiểm tra ở đây: câu truy vấn luôn nhúng bằng ĐÚNG text encoder ghi trong tên collection của M,
và số chiều encoder phải bằng số chiều collection.
`score` là cosine giữa câu truy vấn và caption M sinh cho ảnh (càng gần 1 càng giống). Ảnh lưu ở <data_dir>/images/<file_name>.
"""
import argparse
import json
import time

from retrieval import utf8_stdio
from retrieval.ports import get_text_encoder
from retrieval.store import VectorStore
from retrieval.text_encoder import DEFAULT_TEXT_ENCODER

MAX_K = 100


class Retriever:
    def __init__(self, db="vector_db", url=None, preferred_encoder=DEFAULT_TEXT_ENCODER):
        self.store = VectorStore(db, url)
        self.preferred_encoder = preferred_encoder
        self._models = None

    def close(self):
        self.store.close()

    def models(self, refresh=False):
        """Mỗi model 1 collection. Nếu M có nhiều collection (thử nhiều encoder), ưu tiên preferred_encoder.
        Kết quả được nhớ lại; gọi models(refresh=True) sau khi index thêm (chế độ server)."""
        if self._models is None or refresh:
            out = {}
            for c in self.store.collections():
                if c["count"] and (c["model"] not in out or c["text_encoder"] == self.preferred_encoder):
                    out[c["model"]] = {k: c[k] for k in ("collection", "text_encoder", "dim", "count")}
            self._models = out
        return self._models

    def search(self, query, model, k=10, split=None):
        query = (query or "").strip()
        if not query:
            raise ValueError("câu truy vấn rỗng")
        if not 1 <= int(k) <= MAX_K:
            raise ValueError(f"k phải trong [1, {MAX_K}]")
        available = self.models()
        if model not in available:
            raise ValueError(f"model {model!r} chưa được index; có: {sorted(available)}")
        info = available[model]
        t0 = time.perf_counter()
        enc = get_text_encoder(info["text_encoder"])            # nạp lười, lần đầu chậm (tải/nạp model)
        if enc.dim != info["dim"]:
            raise RuntimeError(f"{info['collection']}: {info['dim']} chiều nhưng encoder cho {enc.dim}")
        vec = enc.encode([query])[0]
        t1 = time.perf_counter()
        hits = self.store.search(info["collection"], vec, int(k), split)
        t2 = time.perf_counter()
        return {
            "query": query, "model": model, "text_encoder": info["text_encoder"], "k": int(k),
            "results": [{"rank": i + 1, "image_id": iid, "file_name": p.get("file_name"), "score": round(s, 4),
                         "caption": p.get("caption"), "split": p.get("split"), "source": p.get("source")}
                        for i, (iid, s, p) in enumerate(hits)],
            "latency_ms": {"encode": round((t1 - t0) * 1000, 1), "search": round((t2 - t1) * 1000, 1),
                           "total": round((t2 - t0) * 1000, 1)},
        }


def main():
    utf8_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query", nargs="?")
    ap.add_argument("--model")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--split", help="chỉ tìm trong 1 split (train / val / test)")
    ap.add_argument("--db", default="vector_db")
    ap.add_argument("--url")
    ap.add_argument("--list", action="store_true", help="liệt kê model đã index")
    a = ap.parse_args()
    r = Retriever(a.db, a.url)
    try:
        if a.list or not a.query:
            print(json.dumps(r.models(), ensure_ascii=False, indent=1))
            return
        if not a.model:
            ap.error("cần --model (xem --list)")
        print(json.dumps(r.search(a.query, a.model, a.k, a.split), ensure_ascii=False, indent=1))
    finally:
        r.close()


if __name__ == "__main__":
    main()
