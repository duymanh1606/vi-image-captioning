"""Hàm tìm kiếm cho tầng API (C): câu tiếng Việt + model M -> danh sách ảnh kèm điểm.

    from retrieval.search import Retriever
    r = Retriever(paths.DB)                          # hoặc Retriever(url="http://localhost:6333")
    r.ports()       # MỌI cổng đã khai báo, kể cả chưa mở -> dropdown (cổng chưa mở hiện mờ, không chọn được)
                    # {"vit_trf": {"label", "state", "searchable", "collection", "text_encoder", "dim", "count", "total"}, ...}
                    # state: closed / indexing / partial / open (xem retrieval/registry.py)
    r.models()      # chỉ cổng tìm được: {"cnn_lstm": {"collection", "text_encoder", "dim", "count", "state"}, ...}
    r.search("hai con chó chạy trên bãi biển", model="vit_trf", k=10)
    # {"query", "model", "text_encoder", "reranker", "k", "results": [{"rank", "image_id", "file_name", "score",
    #   "dense_score", "rerank_score", "caption", "matched_caption", "split", "source"}],
    #   "latency_ms": {"encode", "search", "rerank", "total"}}

    Rerank (2 tầng): tìm vector lấy top rerank_top ứng viên -> cross-encoder chấm lại (câu truy vấn, caption) -> top k.
    r = Retriever(paths.DB, reranker="BAAI/bge-reranker-v2-m3")   # bật mặc định cho mọi lời gọi
    r.search(..., rerank=False)                                      # tắt riêng 1 lời gọi (rerank=True: bật)

    python -m retrieval.search "một người đàn ông đi xe máy trên phố" --model vit_trf --k 5
    python -m retrieval.search "một người đàn ông đi xe máy trên phố" --model vit_trf --rerank
    python -m retrieval.search --list           # cổng tìm được
    python -m retrieval.search --ports          # mọi cổng + trạng thái

Ràng buộc then chốt được kiểm tra ở đây: câu truy vấn luôn nhúng bằng ĐÚNG text encoder ghi trong tên collection của M,
và số chiều encoder phải bằng số chiều collection.
`dense_score` là cosine giữa câu truy vấn và caption M sinh cho ảnh (n-best: caption khớp nhất). `rerank_score` là điểm
cross-encoder (sigmoid, 0..1), chỉ có khi rerank. `score` = điểm dùng để xếp hạng (rerank_score nếu rerank, không thì
dense_score). `matched_caption` = caption khớp nhất trong n-best (theo reranker nếu rerank, không thì theo cosine; null
khi ảnh chỉ có 1 caption hoặc dùng Qdrant server mà không rerank).
Ảnh lưu ở <data_dir>/images/<file_name>.
"""
import argparse
import json
import time
from pathlib import Path

from retrieval import paths, utf8_stdio
from retrieval.paths import DB
from retrieval.ports import get_reranker, get_text_encoder
from retrieval.registry import PORTS, SEARCHABLE, PortClosedError, check_port, port_state, read_status
from retrieval.registry import total_images as count_images
from retrieval.store import VectorStore
from retrieval.reranker import DEFAULT_RERANKER
from retrieval.text_encoder import DEFAULT_TEXT_ENCODER

from retrieval import settings

MAX_K = int(settings.section("retrieval").get("max_k", 100))
RERANK_TOP = int(settings.section("retrieval").get("rerank_top", 50))


def rerank_hits(rr, query, hits):
    """hits [(image_id, cosine, payload)] -> [(image_id, cosine, payload, điểm rerank, caption khớp nhất)] đã xếp lại.
    Mỗi ảnh lấy điểm cao nhất trên mọi caption của nó; caption trùng nhau (hay gặp) chỉ chấm 1 lần."""
    caps = [p.get("captions") or [p.get("caption") or ""] for _, _, p in hits]
    uniq = list(dict.fromkeys(c for cs in caps for c in cs))
    sc = dict(zip(uniq, rr.score(query, uniq).tolist())) if uniq else {}
    out = []
    for (iid, s, p), cs in zip(hits, caps):
        best = max(cs, key=lambda c: sc[c])
        out.append((iid, s, p, sc[best], best))
    return sorted(out, key=lambda h: (h[3], h[1]), reverse=True)     # hoà điểm rerank -> theo cosine


class Retriever:
    def __init__(self, db=DB, url=None, preferred_encoder=DEFAULT_TEXT_ENCODER, status_dir=None,
                 total_images=None, reranker=None, rerank_top=RERANK_TOP):
        self.store = VectorStore(db, url)
        self.preferred_encoder = preferred_encoder
        self.reranker, self.rerank_top = reranker, int(rerank_top)   # reranker: tên, None = mặc định không rerank
        self.status_dir = Path(status_dir) if status_dir else Path(db) / "status"   # retrieval.index ghi vào <db>/status
        self.total_images = count_images() if total_images is None else total_images
        self._ports = None

    def close(self):
        self.store.close()

    def ports(self, refresh=False):
        """MỌI cổng khai báo trong retrieval/registry.py, kể cả chưa mở, theo đúng thứ tự khai báo.
        Mỗi model 1 collection; M có nhiều collection (thử nhiều encoder) thì ưu tiên collection có dữ liệu,
        rồi tới preferred_encoder. Kết quả được nhớ lại; refresh=True để đọc lại DB."""
        if self._ports is None or refresh:
            best = {}
            for c in self.store.collections():
                m, cur = c["model"], best.get(c["model"])
                if m not in PORTS:
                    continue
                key = (c["count"] > 0, c["text_encoder"] == self.preferred_encoder)
                if cur is None or key > (cur["count"] > 0, cur["text_encoder"] == self.preferred_encoder):
                    best[m] = c
            out = {}
            for m, label in PORTS.items():
                c = best.get(m) or {}
                count = c.get("count", 0)
                state = port_state(count, read_status(self.status_dir, c["collection"]) if c else None,
                                   self.total_images)
                out[m] = {"label": label, "state": state, "searchable": state in SEARCHABLE,
                          "collection": c.get("collection"), "text_encoder": c.get("text_encoder"),
                          "dim": c.get("dim"), "count": count, "total": self.total_images}
            self._ports = out
        return self._ports

    def models(self, refresh=False):
        """Chỉ các cổng tìm được (partial / open). Giữ dạng cũ cho tầng API, thêm "state"."""
        return {m: {k: p[k] for k in ("collection", "text_encoder", "dim", "count", "state")}
                for m, p in self.ports(refresh).items() if p["searchable"]}

    def reranker_for(self, rerank=None):
        """Tên reranker dùng cho 1 lời gọi: None -> theo self.reranker; True -> self.reranker hoặc mặc định; False -> tắt."""
        if rerank is None:
            return self.reranker
        return (self.reranker or DEFAULT_RERANKER) if rerank else None

    def search(self, query, model, k=10, split=None, rerank=None):
        query = (query or "").strip()
        if not query:
            raise ValueError("câu truy vấn rỗng")
        if not 1 <= int(k) <= MAX_K:
            raise ValueError(f"k phải trong [1, {MAX_K}]")
        check_port(model)                                        # mã lạ -> UnknownPortError
        info = self.ports()[model]
        if not info["searchable"]:                               # có thể vừa mở xong (Qdrant server): đọc lại 1 lần
            info = self.ports(refresh=True)[model]
        if not info["searchable"]:
            raise PortClosedError(f"cổng {model!r} ({info['label']}) chưa mở, trạng thái {info['state']}; "
                                  f"cổng tìm được: {sorted(self.models())}")
        t0 = time.perf_counter()
        enc = get_text_encoder(info["text_encoder"])            # nạp lười, lần đầu chậm (tải/nạp model)
        if enc.dim != info["dim"]:
            raise RuntimeError(f"{info['collection']}: {info['dim']} chiều nhưng encoder cho {enc.dim}")
        rr_name = self.reranker_for(rerank)
        vec = enc.encode([query])[0]
        t1 = time.perf_counter()
        hits = self.store.search(info["collection"], vec, max(int(k), self.rerank_top) if rr_name else int(k), split)
        t2 = time.perf_counter()
        if rr_name:
            hits = rerank_hits(get_reranker(rr_name), query, hits)[:int(k)]
        else:
            hits = [(iid, s, p, None, p.get("matched_caption")) for iid, s, p in hits]   # chỉ chế độ local
        t3 = time.perf_counter()
        return {
            "query": query, "model": model, "text_encoder": info["text_encoder"], "reranker": rr_name, "k": int(k),
            "results": [{"rank": i + 1, "image_id": iid, "file_name": p.get("file_name"),
                         "score": round(rs if rs is not None else s, 4), "dense_score": round(s, 4),
                         "rerank_score": None if rs is None else round(rs, 4),
                         "caption": p.get("caption"), "matched_caption": mc,
                         "split": p.get("split"), "source": p.get("source")}
                        for i, (iid, s, p, rs, mc) in enumerate(hits)],
            "latency_ms": {"encode": round((t1 - t0) * 1000, 1), "search": round((t2 - t1) * 1000, 1),
                           "rerank": round((t3 - t2) * 1000, 1), "total": round((t3 - t0) * 1000, 1)},
        }


def main():
    utf8_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query", nargs="?")
    ap.add_argument("--model")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--split", help="chỉ tìm trong 1 split (train / val / test)")
    ap.add_argument("--rerank", action="store_true", help="xếp lại top --rerank_top bằng cross-encoder")
    ap.add_argument("--reranker", default=DEFAULT_RERANKER)
    ap.add_argument("--rerank_top", type=int, default=RERANK_TOP)
    ap.add_argument("--db", default=DB)
    ap.add_argument("--url")
    ap.add_argument("--list", action="store_true", help="liệt kê cổng tìm được")
    ap.add_argument("--ports", action="store_true", help="liệt kê mọi cổng đã khai báo + trạng thái")
    a = ap.parse_args()
    r = Retriever(a.db, a.url, reranker=a.reranker if a.rerank else None, rerank_top=a.rerank_top)
    try:
        if a.ports:
            print(json.dumps(r.ports(), ensure_ascii=False, indent=1))
            return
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
