"""Đo recall và độ trễ của tìm kiếm ảnh bằng câu, cho từng model, trên split test (mặc định).

    python -m retrieval.evaluate --models human cnn_lstm vit_trf cnn_trf qwen
    python -m retrieval.evaluate --models human --text_encoder hash        # chạy thử offline
    python -m retrieval.evaluate --models vit_trf qwen --reranker BAAI/bge-reranker-v2-m3 --rerank_top 50

Thiết lập (chuẩn text -> image retrieval như COCO / Flickr30k):
    corpus    ảnh của split (test: 789 ảnh), mỗi ảnh 1 vector = caption mô hình M sinh ra
              (n-best: nhiều vector / ảnh, điểm ảnh = max cosine trên các caption, đúng như MaxSim của Qdrant)
    rerank    --reranker: top --rerank_top ảnh theo cosine được cross-encoder chấm lại và xếp lên trước phần còn lại
    truy vấn  mọi caption NGƯỜI VIẾT của split, TRỪ câu đầu mỗi ảnh (câu đầu là corpus của baseline "human")
              -> mọi model chấm trên cùng một bộ ~3.1k truy vấn; đáp án đúng = ảnh gốc của câu
    chỉ số    Recall@K, MRR, median rank. Ngẫu nhiên: R@K ≈ K / số ảnh.
    hoà điểm  nhiều ảnh có caption giống hệt nhau (hay gặp với CNN-LSTM) -> điểm bằng nhau. Tính theo kỳ vọng khi
              xếp ngẫu nhiên các ảnh hoà điểm, KHÔNG xếp ảnh đúng lên đầu (nếu không recall bị thổi phồng).

Recall tính chính xác bằng numpy trên vector đọc từ DB (tìm cosine chính xác cho thứ hạng y hệt). Kèm 2 phép đo:
    db_agree@10  tỷ lệ top-10 Qdrant trả về nằm trong top-10 tính tay (local: 1.0; server HNSW < 1 = ANN mất recall)
    độ trễ       p50 / p95 của Retriever.search() (nhúng câu + tìm) trên TOÀN BỘ collection, đúng như ứng dụng gọi
Kết quả: <out>.json + <out>.md (bảng dán thẳng vào báo cáo).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from retrieval import utf8_stdio
from retrieval.captions import DATA_DIR, load_refs
from retrieval.paths import DB
from retrieval.ports import get_reranker, get_text_encoder
from retrieval.search import RERANK_TOP, Retriever
from retrieval.store import collection_name

TIE_EPS = 1e-5


def rank_stats(S, gold_col, ks):
    """S: (n_query, n_img) điểm; gold_col: cột ảnh đúng. Thứ hạng ảnh đúng ~ đều trên [g+1, g+t+1]
    (g ảnh điểm cao hơn, t ảnh khác hoà điểm). Trả recall@k, MRR và thứ hạng kỳ vọng theo đúng phân phối đó."""
    gold = S[np.arange(len(S)), gold_col][:, None]
    g = (S > gold + TIE_EPS).sum(1)
    t = (np.abs(S - gold) <= TIE_EPS).sum(1) - 1
    H = np.concatenate([[0.0], np.cumsum(1.0 / np.arange(1, S.shape[1] + 1))])     # số điều hoà H[n]
    out = {f"R@{k}": float(np.mean(np.clip((k - g) / (t + 1), 0, 1))) for k in ks}
    out["MRR"] = float(np.mean((H[g + t + 1] - H[g]) / (t + 1)))
    out["MedR"] = float(np.median(g + (t + 2) / 2))
    return out


def rerank_scores(S, caps, queries, rr, top):
    """Điểm sau rerank: top `top` ảnh của mỗi truy vấn = 10 + điểm cross-encoder (max trên các caption của ảnh),
    luôn đứng trên các ảnh còn lại (giữ cosine). caps: list caption theo cột."""
    S2 = S.copy()
    top = min(top, S.shape[1])
    for i, (_, q) in enumerate(tqdm(queries, desc=f"rerank {rr.name}", unit="câu", mininterval=10)):
        cols = np.argpartition(-S[i], top - 1)[:top]
        uniq = list(dict.fromkeys(c for j in cols for c in caps[j]))
        sc = dict(zip(uniq, rr.score(q, uniq).tolist()))
        S2[i, cols] = [10 + max(sc[c] for c in caps[j]) for j in cols]
    return S2


def evaluate_model(r, model, text_encoder, data_dir, split, ks, latency_n, seed=0, reranker=None,
                   rerank_top=RERANK_TOP):
    name = collection_name(model, text_encoder)
    multi = r.store.is_multi(name)
    recs = r.store.scroll(name, fields=("caption", "captions"), with_vectors=True, split=split)
    if not recs:
        raise SystemExit(f"{name} chưa có ảnh nào của split {split}: chạy retrieval.index trước")
    refs = load_refs(data_dir, split)
    if len(recs) < len(refs):
        print(f"CẢNH BÁO {name}: mới có {len(recs)}/{len(refs)} ảnh {split} -> recall chưa so sánh được với model khác")
    ids = [p.id for p in recs]
    vecs = [p.vector if multi else [p.vector] for p in recs]          # mỗi ảnh: list vector (1 hoặc n-best)
    C = np.asarray([v for vs in vecs for v in vs], np.float32)
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    starts = np.concatenate([[0], np.cumsum([len(vs) for vs in vecs])[:-1]])
    col = {iid: j for j, iid in enumerate(ids)}
    queries = [(col[iid], cap) for iid in ids for cap in refs.get(iid, [])[1:]]
    enc = get_text_encoder(text_encoder)
    Q = enc.encode([q for _, q in queries])
    S = np.maximum.reduceat(Q @ C.T, starts, axis=1) if multi else Q @ C.T   # MaxSim theo ảnh
    gold = np.array([c for c, _ in queries])
    res = {"model": model, "text_encoder": text_encoder, "split": split, "n_images": len(ids),
           "n_images_split": len(refs), "n_queries": len(queries),
           "captions_per_image": round(len(C) / len(ids), 2), "reranker": reranker or "-",
           "unique_captions": round(len({p.payload["caption"].strip().lower() for p in recs}) / len(recs), 4)}
    if reranker:
        caps = [p.payload.get("captions") or [p.payload["caption"]] for p in recs]
        res.update({f"dense_{k}": v for k, v in rank_stats(S, gold, ks).items()})
        S = rerank_scores(S, caps, queries, get_reranker(reranker), rerank_top)
        res["rerank_top"] = rerank_top
    res.update(rank_stats(S, gold, ks))

    rng = np.random.default_rng(seed)
    sample = rng.choice(len(queries), size=min(latency_n, len(queries)), replace=False)
    agree = []
    top = min(10, len(ids))
    S_dense = np.maximum.reduceat(Q @ C.T, starts, axis=1) if multi else Q @ C.T
    for i in sample[:200]:                                      # Qdrant (cùng split) vs top-10 tính tay (chưa rerank)
        kth = np.sort(S_dense[i])[-top]
        agree += [s >= kth - 1e-4 for _, s, _ in r.store.search(name, Q[i], top, split)]
    res["db_agree@10"] = round(float(np.mean(agree)), 4)

    r.preferred_encoder = text_encoder
    r.reranker, r.rerank_top = reranker, rerank_top
    r.models(refresh=True)
    for i in sample[:3]:                                        # khởi động (nạp encoder, cache)
        r.search(queries[i][1], model, 10)
    parts = ("encode", "search", "rerank", "total")
    lat = np.array([[r.search(queries[i][1], model, 10)["latency_ms"][p] for p in parts] for i in sample])
    for j, part in enumerate(parts):
        res[f"{part}_p50_ms"] = round(float(np.percentile(lat[:, j], 50)), 1)
        res[f"{part}_p95_ms"] = round(float(np.percentile(lat[:, j], 95)), 1)
    res["corpus_size"] = r.models()[model]["count"]
    res["device"] = getattr(enc, "device", "?")
    return res


def to_markdown(rows, ks):
    cols = ["model", "captions_per_image", "reranker", "n_images", "n_queries", "unique_captions"] + \
           [f"R@{k}" for k in ks] + ["MRR", "MedR", "db_agree@10", "corpus_size", "encode_p50_ms", "search_p50_ms",
                                     "rerank_p50_ms", "total_p95_ms"]
    pct = {f"R@{k}" for k in ks} | {"MRR", "unique_captions"}
    def fmt(r, c):
        v = r.get(c, "-")
        if isinstance(v, str):
            return v
        if c == "n_images" and v < r["n_images_split"]:
            return f"{v}/{r['n_images_split']} ⚠"          # chưa index đủ ảnh của split -> không so sánh được
        return f"{100 * v:.1f}" if c in pct else (f"{v:g}" if isinstance(v, float) else str(v))
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(r, c) for c in cols) + " |" for r in rows]
    n = rows[0]["n_images_split"]
    lines += ["", f"Text encoder: {rows[0]['text_encoder']} | split {rows[0]['split']} | R@K, MRR, unique_captions "
                  f"tính theo %. Ngẫu nhiên: " + ", ".join(f"R@{k} ≈ {100 * min(1, k / n):.1f}" for k in ks) +
              f". Độ trễ đo trên {rows[0]['device']}, mỗi truy vấn tìm trên toàn bộ corpus_size ảnh của model."]
    return "\n".join(lines)


def main():
    utf8_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--text_encoder", default=None, help="mặc định: BAAI/bge-m3")
    ap.add_argument("--split", default="test")
    ap.add_argument("--k", type=int, nargs="+", default=[1, 5, 10])
    ap.add_argument("--latency_n", type=int, default=200, help="số truy vấn đo độ trễ")
    ap.add_argument("--reranker", help="vd BAAI/bge-reranker-v2-m3 (hash: chạy thử offline); bỏ trống = không rerank")
    ap.add_argument("--rerank_top", type=int, default=RERANK_TOP)
    ap.add_argument("--db", default=DB)
    ap.add_argument("--url")
    ap.add_argument("--data_dir", default=DATA_DIR)
    ap.add_argument("--out", default="results/retrieval_test", help="ghi <out>.json và <out>.md")
    a = ap.parse_args()

    r = Retriever(a.db, a.url)
    enc_name = a.text_encoder or r.preferred_encoder
    try:
        rows = []
        for m in a.models:
            rows.append(evaluate_model(r, m, enc_name, a.data_dir, a.split, a.k, a.latency_n,
                                       reranker=a.reranker, rerank_top=a.rerank_top))
            print({k: round(v, 4) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
    finally:
        r.close()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    md = to_markdown(rows, a.k)
    out.with_suffix(".md").write_text(md + "\n", encoding="utf-8")
    print("\n" + md + f"\n-> {out}.json, {out}.md")


if __name__ == "__main__":
    main()
