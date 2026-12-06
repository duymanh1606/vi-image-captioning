"""Vector DB: Qdrant. Mỗi cặp (model M, text encoder) là một collection riêng = "không gian riêng của M".

Schema
    tên collection   <model>__<text encoder, '/' đổi thành '--'>     vd  vit_trf__BAAI--bge-m3
                     -> đọc ngược ra model + encoder từ tên, không cần file manifest riêng
    vector           1 vector / ảnh, số chiều = dim của text encoder, khoảng cách cosine
                     corpus có n-best ("captions") -> collection multivector: mỗi ảnh 1 vector / caption, điểm của ảnh
                     = MaxSim = cosine với caption khớp nhất (Qdrant tự gộp, kết quả vẫn mỗi ảnh 1 dòng)
    point id         image_id (duy nhất trên cả 3 split)
    payload          image_id, file_name, split, source, caption (caption mô hình M sinh cho ảnh, câu hiển thị)
                     + captions (n-best, đúng thứ tự vector) nếu multivector

Hai chế độ, cùng một code:
    VectorStore(paths.DB)                      Qdrant local: một thư mục trên đĩa, không cần server (khi dev)
    VectorStore(url="http://localhost:6333")    Qdrant server chạy bằng Docker (khi đóng gói, nhiều process cùng đọc)
Chế độ local chỉ cho MỘT process mở thư mục DB một lúc: đang chạy API thì dừng API rồi mới index, hoặc dùng server.
Tìm ở chế độ local: Qdrant local tính brute-force bằng Python (~45 ms / 8k vector, multivector chậm gấp ~4) -> lần tìm
đầu nạp cả collection vào RAM (float32) rồi tìm bằng numpy (vài ms), kết quả y hệt (cosine chính xác).
Chỉ 1 process mở được DB local nên cache không bị cũ; ghi qua chính store này (ensure / upsert) thì cache bị xoá.
"""
import numpy as np

from retrieval import paths
from retrieval.captions import check_model_code
from retrieval.paths import DB

SEP = "__"
PAYLOAD_FIELDS = ("image_id", "file_name", "split", "source", "caption")


def collection_name(model, text_encoder):
    return f"{check_model_code(model)}{SEP}{text_encoder.replace('/', '--')}"


def parse_collection(name):
    model, enc = name.split(SEP, 1)
    return model, enc.replace("--", "/")


def split_filter(split):
    if not split:
        return None
    from qdrant_client import models
    return models.Filter(must=[models.FieldCondition(key="split", match=models.MatchValue(value=split))])


class VectorStore:
    def __init__(self, path=DB, url=None):
        from qdrant_client import QdrantClient
        self.url = url
        self.client = QdrantClient(url=url) if url else QdrantClient(path=str(path))
        self._multi = {}
        self._mem = {}                         # chế độ local: name -> ma trận vector trong RAM (xem _memory)

    def close(self):
        self.client.close()

    # ---- thông tin ----
    def dim(self, name):
        return self.client.get_collection(name).config.params.vectors.size

    def is_multi(self, name):
        """Collection multivector (nhiều caption / ảnh, MaxSim)? Nhớ lại theo tên."""
        if name not in self._multi:
            self._multi[name] = self.client.get_collection(name).config.params.vectors.multivector_config is not None
        return self._multi[name]

    def count(self, name):
        return self.client.count(name, exact=True).count

    def collections(self):
        """[{collection, model, text_encoder, dim, count}] cho mọi collection đúng schema."""
        out = []
        for c in sorted(self.client.get_collections().collections, key=lambda c: c.name):
            if SEP in c.name:
                model, enc = parse_collection(c.name)
                out.append({"collection": c.name, "model": model, "text_encoder": enc,
                            "dim": self.dim(c.name), "count": self.count(c.name), "multi": self.is_multi(c.name)})
        return out

    # ---- ghi ----
    def ensure(self, model, text_encoder, dim, recreate=False, multi=False):
        """Tạo collection nếu chưa có. Đã có mà khác số chiều / khác kiểu 1-vector vs multivector -> báo lỗi."""
        from qdrant_client import models
        name = collection_name(model, text_encoder)
        self._multi.pop(name, None)
        self._mem.pop(name, None)
        if recreate and self.client.collection_exists(name):
            self.client.delete_collection(name)
        if not self.client.collection_exists(name):
            mv = models.MultiVectorConfig(comparator=models.MultiVectorComparator.MAX_SIM) if multi else None
            self.client.create_collection(name, vectors_config=models.VectorParams(
                size=dim, distance=models.Distance.COSINE, multivector_config=mv))
            if self.url:                       # payload index chỉ có tác dụng ở chế độ server
                for f in ("split", "source"):
                    self.client.create_payload_index(name, field_name=f,
                                                     field_schema=models.PayloadSchemaType.KEYWORD)
        elif self.dim(name) != dim:
            raise ValueError(f"{name} có {self.dim(name)} chiều, encoder cho {dim} chiều -> chạy lại với --recreate")
        elif self.is_multi(name) != multi:
            kind = lambda m: "nhiều caption / ảnh" if m else "1 caption / ảnh"
            raise ValueError(f"{name} đang {kind(self.is_multi(name))} nhưng corpus {kind(multi)} -> chạy lại với --recreate")
        return name

    def upsert(self, name, rows, vectors):
        """vectors: np.ndarray (n, dim) cho collection 1-vector; list n mảng (n_caption_i, dim) cho multivector
        (rows[i]["captions"] đúng thứ tự vector)."""
        from qdrant_client import models
        self._mem.pop(name, None)
        multi = self.is_multi(name)
        payloads = [{k: r.get(k, "") for k in PAYLOAD_FIELDS} for r in rows]
        if multi:
            for p, r in zip(payloads, rows):
                p["captions"] = list(r.get("captions") or [r["caption"]])
        self.client.upsert(name, wait=True, points=models.Batch(
            ids=[r["image_id"] for r in rows], vectors=[v.tolist() for v in vectors] if multi else vectors.tolist(),
            payloads=payloads))

    # ---- đọc ----
    def scroll(self, name, fields=("caption",), with_vectors=False, split=None):
        """Đọc toàn bộ collection theo trang -> list Record (id, payload chỉ gồm fields, vector nếu cần)."""
        out, offset = [], None
        while True:
            pts, offset = self.client.scroll(name, scroll_filter=split_filter(split), limit=2048, offset=offset,
                                             with_payload=list(fields), with_vectors=with_vectors)
            out += pts
            if offset is None:
                return out

    def _memory(self, name):
        """Nạp 1 lần: id, payload, split, ma trận mọi vector (đã chuẩn hoá L2) + vị trí bắt đầu của từng ảnh."""
        if name not in self._mem:
            recs = self.scroll(name, fields=PAYLOAD_FIELDS + ("captions",), with_vectors=True)
            vecs = [r.vector if self.is_multi(name) else [r.vector] for r in recs]
            M = np.asarray([v for vs in vecs for v in vs], np.float32).reshape(-1, self.dim(name))
            M /= np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)
            self._mem[name] = {"ids": [r.id for r in recs], "payloads": [r.payload for r in recs],
                               "split": np.array([r.payload.get("split", "") for r in recs]), "M": M,
                               "starts": np.concatenate([[0], np.cumsum([len(vs) for vs in vecs])[:-1]]).astype(int)}
        return self._mem[name]

    def search(self, name, vector, k=10, split=None):
        """-> [(image_id, score cosine, payload)] sắp theo điểm giảm dần."""
        if not self.url:
            m = self._memory(name)
            if not m["ids"]:
                return []
            q = np.asarray(vector, np.float32)
            flat = m["M"] @ (q / max(float(np.linalg.norm(q)), 1e-9))
            multi = len(flat) != len(m["ids"])
            s = np.maximum.reduceat(flat, m["starts"]) if multi else flat      # MaxSim theo ảnh
            if split:
                s = np.where(m["split"] == split, s, -np.inf)
            k = min(k, int(np.isfinite(s).sum()))
            top = np.argpartition(-s, k - 1)[:k] if k else []
            top = sorted(top, key=lambda j: -s[j])
            out = []
            for j in top:
                p = m["payloads"][j]
                if multi and p.get("captions"):                   # caption khớp nhất trong n-best của ảnh
                    a = m["starts"][j]
                    p = {**p, "matched_caption": p["captions"][int(np.argmax(flat[a:a + len(p["captions"])]))]}
                out.append((m["ids"][j], float(s[j]), p))
            return out
        q = [float(x) for x in vector]
        res = self.client.query_points(name, query=[q] if self.is_multi(name) else q, limit=k,
                                       query_filter=split_filter(split), with_payload=True)
        return [(p.id, p.score, p.payload) for p in res.points]
