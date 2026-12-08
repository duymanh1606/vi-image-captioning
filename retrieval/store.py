import numpy as np

from retrieval import paths
from retrieval.captions import check_model_code
from retrieval.paths import DB

SEP = "__"
PAYLOAD_FIELDS = ("image_id", "file_name", "split", "source", "caption")


def collection_name(model, text_encoder):
    # Tạo tên collection Qdrant theo chuẩn <model>__<encoder> (đổi '/' thành '--')
    return f"{check_model_code(model)}{SEP}{text_encoder.replace('/', '--')}"


def parse_collection(name):
    # Tách tên collection Qdrant thành cặp (mã model, tên text encoder)
    model, enc = name.split(SEP, 1)
    return model, enc.replace("--", "/")


def split_filter(split):
    # Tạo bộ lọc Qdrant theo trường payload split (hoặc None nếu không lọc)
    if not split:
        return None
    from qdrant_client import models
    return models.Filter(must=[models.FieldCondition(key="split", match=models.MatchValue(value=split))])


class VectorStore:
    def __init__(self, path=DB, url=None):
        # Kết nối Qdrant server qua URL nếu có, ngược lại mở Qdrant local tại path
        from qdrant_client import QdrantClient
        self.url = url
        self.client = QdrantClient(url=url) if url else QdrantClient(path=str(path))
        self._multi = {}
        self._mem = {}

    def close(self):
        # Đóng kết nối Qdrant client và giải phóng lock DB local
        self.client.close()

    def dim(self, name):
        # Lấy số chiều vector cấu hình trên collection
        return self.client.get_collection(name).config.params.vectors.size

    def is_multi(self, name):
        # Kiểm tra và cache xem collection có dùng cấu hình multi-vector hay không
        if name not in self._multi:
            self._multi[name] = self.client.get_collection(name).config.params.vectors.multivector_config is not None
        return self._multi[name]

    def count(self, name):
        # Đếm chính xác số điểm (ảnh) hiện có trong collection
        return self.client.count(name, exact=True).count

    def collections(self):
        # Liệt kê thông tin chi tiết mọi collection đúng schema trong Qdrant
        out = []
        for c in sorted(self.client.get_collections().collections, key=lambda c: c.name):
            if SEP in c.name:
                model, enc = parse_collection(c.name)
                out.append({"collection": c.name, "model": model, "text_encoder": enc,
                            "dim": self.dim(c.name), "count": self.count(c.name), "multi": self.is_multi(c.name)})
        return out

    def ensure(self, model, text_encoder, dim, recreate=False, multi=False):
        # Tạo mới hoặc kiểm tra khớp số chiều và chế độ multi-vector của collection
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
            if self.url:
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
        # Ghi hoặc cập nhật lô vector và payload của các ảnh vào collection và xoá cache RAM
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

    def scroll(self, name, fields=("caption",), with_vectors=False, split=None):
        # Cuộn lấy toàn bộ điểm trong collection (hỗ trợ lọc theo split và lấy kèm vector)
        out, offset = [], None
        while True:
            pts, offset = self.client.scroll(name, scroll_filter=split_filter(split), limit=2048, offset=offset,
                                             with_payload=list(fields), with_vectors=with_vectors)
            out += pts
            if offset is None:
                return out

    def _memory(self, name):
        # Nạp toàn bộ vector và payload của collection local vào ma trận numpy trên RAM để tìm nhanh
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
        # Tìm top-k ảnh gần nhất bằng nhân ma trận (chế độ local) hoặc query_points (Qdrant server)
        if not self.url:
            m = self._memory(name)
            if not m["ids"]:
                return []
            q = np.asarray(vector, np.float32)
            flat = m["M"] @ (q / max(float(np.linalg.norm(q)), 1e-9))
            multi = len(flat) != len(m["ids"])
            s = np.maximum.reduceat(flat, m["starts"]) if multi else flat
            if split:
                s = np.where(m["split"] == split, s, -np.inf)
            k = min(k, int(np.isfinite(s).sum()))
            top = np.argpartition(-s, k - 1)[:k] if k else []
            top = sorted(top, key=lambda j: -s[j])
            out = []
            for j in top:
                p = m["payloads"][j]
                if multi and p.get("captions"):
                    a = m["starts"][j]
                    p = {**p, "matched_caption": p["captions"][int(np.argmax(flat[a:a + len(p["captions"])]))]}
                out.append((m["ids"][j], float(s[j]), p))
            return out
        q = [float(x) for x in vector]
        res = self.client.query_points(name, query=[q] if self.is_multi(name) else q, limit=k,
                                       query_filter=split_filter(split), with_payload=True)
        return [(p.id, p.score, p.payload) for p in res.points]
