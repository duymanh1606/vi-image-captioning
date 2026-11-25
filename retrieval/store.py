"""Vector DB: Qdrant. Mỗi cặp (model M, text encoder) là một collection riêng = "không gian riêng của M".

Schema
    tên collection   <model>__<text encoder, '/' đổi thành '--'>     vd  vit_trf__BAAI--bge-m3
                     -> đọc ngược ra model + encoder từ tên, không cần file manifest riêng
    vector           1 vector / ảnh, số chiều = dim của text encoder, khoảng cách cosine
    point id         image_id (duy nhất trên cả 3 split)
    payload          image_id, file_name, split, source, caption (caption mô hình M sinh cho ảnh)

Hai chế độ, cùng một code:
    VectorStore("vector_db")                    Qdrant local: một thư mục trên đĩa, không cần server (khi dev)
    VectorStore(url="http://localhost:6333")    Qdrant server chạy bằng Docker (khi đóng gói, nhiều process cùng đọc)
Chế độ local chỉ cho MỘT process mở thư mục DB một lúc: đang chạy API thì dừng API rồi mới index, hoặc dùng server.
"""
from retrieval.captions import check_model_code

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
    def __init__(self, path="vector_db", url=None):
        from qdrant_client import QdrantClient
        self.url = url
        self.client = QdrantClient(url=url) if url else QdrantClient(path=str(path))

    def close(self):
        self.client.close()

    # ---- thông tin ----
    def dim(self, name):
        return self.client.get_collection(name).config.params.vectors.size

    def count(self, name):
        return self.client.count(name, exact=True).count

    def collections(self):
        """[{collection, model, text_encoder, dim, count}] cho mọi collection đúng schema."""
        out = []
        for c in sorted(self.client.get_collections().collections, key=lambda c: c.name):
            if SEP in c.name:
                model, enc = parse_collection(c.name)
                out.append({"collection": c.name, "model": model, "text_encoder": enc,
                            "dim": self.dim(c.name), "count": self.count(c.name)})
        return out

    # ---- ghi ----
    def ensure(self, model, text_encoder, dim, recreate=False):
        """Tạo collection nếu chưa có. Đã có mà khác số chiều -> báo lỗi (vi phạm ràng buộc cùng model, cùng chiều)."""
        from qdrant_client import models
        name = collection_name(model, text_encoder)
        if recreate and self.client.collection_exists(name):
            self.client.delete_collection(name)
        if not self.client.collection_exists(name):
            self.client.create_collection(name, vectors_config=models.VectorParams(size=dim,
                                                                                   distance=models.Distance.COSINE))
            if self.url:                       # payload index chỉ có tác dụng ở chế độ server
                for f in ("split", "source"):
                    self.client.create_payload_index(name, field_name=f,
                                                     field_schema=models.PayloadSchemaType.KEYWORD)
        elif self.dim(name) != dim:
            raise ValueError(f"{name} có {self.dim(name)} chiều, encoder cho {dim} chiều -> chạy lại với --recreate")
        return name

    def upsert(self, name, rows, vectors):
        from qdrant_client import models
        self.client.upsert(name, wait=True, points=models.Batch(
            ids=[r["image_id"] for r in rows], vectors=vectors.tolist(),
            payloads=[{k: r.get(k, "") for k in PAYLOAD_FIELDS} for r in rows]))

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

    def search(self, name, vector, k=10, split=None):
        """-> [(image_id, score cosine, payload)] sắp theo điểm giảm dần."""
        res = self.client.query_points(name, query=[float(x) for x in vector], limit=k,
                                       query_filter=split_filter(split), with_payload=True)
        return [(p.id, p.score, p.payload) for p in res.points]
