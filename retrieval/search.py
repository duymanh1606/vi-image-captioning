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
    # Chấm điểm lại top ứng viên bằng cross-encoder và sắp xếp lại theo điểm rerank
    caps = [p.get("captions") or [p.get("caption") or ""] for _, _, p in hits]
    uniq = list(dict.fromkeys(c for cs in caps for c in cs))
    sc = dict(zip(uniq, rr.score(query, uniq).tolist())) if uniq else {}
    out = []
    for (iid, s, p), cs in zip(hits, caps):
        best = max(cs, key=lambda c: sc[c])
        out.append((iid, s, p, sc[best], best))
    return sorted(out, key=lambda h: (h[3], h[1]), reverse=True)


class Retriever:
    def __init__(self, db=DB, url=None, preferred_encoder=DEFAULT_TEXT_ENCODER, status_dir=None,
                 total_images=None, reranker=None, rerank_top=RERANK_TOP):
        # Khởi tạo kết nối VectorStore cùng cấu hình encoder, reranker và thư mục trạng thái
        self.store = VectorStore(db, url)
        self.preferred_encoder = preferred_encoder
        self.reranker, self.rerank_top = reranker, int(rerank_top)
        self.status_dir = Path(status_dir) if status_dir else Path(db) / "status"
        self.total_images = count_images() if total_images is None else total_images
        self._ports = None

    def close(self):
        # Đóng kết nối VectorStore
        self.store.close()

    def ports(self, refresh=False):
        # Tổng hợp và cache trạng thái (open/partial/indexing/closed) của mọi cổng trong PORTS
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
        # Lọc ra danh sách các cổng đang có thể tìm kiếm được (partial hoặc open)
        return {m: {k: p[k] for k in ("collection", "text_encoder", "dim", "count", "state")}
                for m, p in self.ports(refresh).items() if p["searchable"]}

    def reranker_for(self, rerank=None):
        # Quyết định tên reranker sẽ dùng cho truy vấn dựa trên cấu hình server và cờ request
        if rerank is None:
            return self.reranker
        return (self.reranker or DEFAULT_RERANKER) if rerank else None

    def search(self, query, model, k=10, split=None, rerank=None):
        # Nhúng câu truy vấn, tìm kiếm trong collection của model, tuỳ chọn rerank và đo độ trễ
        query = (query or "").strip()
        if not query:
            raise ValueError("câu truy vấn rỗng")
        if not 1 <= int(k) <= MAX_K:
            raise ValueError(f"k phải trong [1, {MAX_K}]")
        check_port(model)
        info = self.ports()[model]
        if not info["searchable"]:
            info = self.ports(refresh=True)[model]
        if not info["searchable"]:
            raise PortClosedError(f"cổng {model!r} ({info['label']}) chưa mở, trạng thái {info['state']}; "
                                  f"cổng tìm được: {sorted(self.models())}")
        t0 = time.perf_counter()
        enc = get_text_encoder(info["text_encoder"])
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
            hits = [(iid, s, p, None, p.get("matched_caption")) for iid, s, p in hits]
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
    # Chạy CLI để liệt kê trạng thái các cổng hoặc tìm thử một câu truy vấn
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
