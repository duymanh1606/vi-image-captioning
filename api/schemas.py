"""Hợp đồng JSON của API (docs/PLAN_C_api.md mục 3). Cũng là nguồn của docs/openapi.json -> kiểu dữ liệu cho frontend."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

MAX_K = 50
QUERY_MAX_LEN = 200

Query = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=QUERY_MAX_LEN)]
Split = Literal["train", "val", "test"]
State = Literal["closed", "indexing", "partial", "open", "misconfigured"]


class _Model(BaseModel):
    model_config = ConfigDict(protected_namespaces=())


# ---------- lỗi ----------
class ErrorInfo(_Model):
    code: str = Field(examples=["MODEL_NOT_READY"])
    message: str
    details: dict | list | None = None


class ErrorBody(_Model):
    error: ErrorInfo
    request_id: str | None


# ---------- hệ thống ----------
class Health(_Model):
    status: Literal["ok"]


class Ready(_Model):
    ready: bool
    searchable: list[str]


# ---------- danh sách model ----------
class Progress(_Model):
    done: int
    total: int
    eta_s: float | None


class ModelInfo(_Model):
    code: str = Field(examples=["vit_trf"])
    label: str = Field(examples=["ViT (CLIP) + Transformer"])
    state: State
    searchable: bool = Field(description="chỉ true khi state là partial hoặc open")
    count: int = Field(description="số ảnh đã có vector")
    total: int = Field(description="tổng số ảnh trong kho")
    coverage: float = Field(description="count / total")
    text_encoder: str | None
    dim: int | None
    reference: bool = Field(description="cổng tham chiếu (caption người viết), không phải mô hình")
    progress: Progress | None = Field(description="chỉ có khi state = indexing")


class ModelsResponse(_Model):
    default_model: str | None
    models: list[ModelInfo]


# ---------- tìm kiếm ----------
class SearchRequest(_Model):
    model_config = ConfigDict(protected_namespaces=(), extra="forbid", json_schema_extra={
        "examples": [{"query": "hai con chó chạy trên bãi biển", "model": "vit_trf", "k": 12, "split": None}]})

    query: Query
    model: str = Field(description="mã model, lấy từ GET /api/models")
    k: int = Field(12, ge=1, le=MAX_K)
    split: Split | None = Field(None, description="chỉ tìm trong 1 split; null = toàn bộ kho")


class SearchResult(_Model):
    rank: int
    image_id: int
    score: float = Field(description="cosine giữa câu truy vấn và caption; chỉ so được trong cùng 1 model")
    caption: str = Field(description="caption model này sinh cho ảnh")
    split: str
    source: str
    image_url: str
    thumb_url: str


class SearchLatency(_Model):
    encode: float
    search: float
    total: float


class SearchResponse(_Model):
    request_id: str
    query: str
    model: str
    model_label: str
    text_encoder: str
    k: int
    coverage: float
    results: list[SearchResult]
    latency_ms: SearchLatency


# ---------- ảnh ----------
class ImageMeta(_Model):
    image_id: int
    split: str
    source: str
    references: list[str] = Field(description="các caption người viết cho ảnh")
