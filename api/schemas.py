"""Hợp đồng JSON của API (docs/PLAN_C_api.md mục 3). Cũng là nguồn của docs/openapi.json -> kiểu dữ liệu cho frontend."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from retrieval import settings

# giới hạn request + mặc định của giao diện: config/app.yaml (mục limits, ui)
_L, _U = settings.section("limits"), settings.section("ui")
MAX_K = int(_L.get("max_k", 50))
COMPARE_MAX_K = int(_L.get("compare_max_k", 20))
COMPARE_MAX_MODELS = int(_L.get("compare_max_models", 6))
QUERY_MAX_LEN = int(_L.get("query_max_len", 200))
SEARCH_K = min(int(_U.get("search_k", 12)), MAX_K)
COMPARE_K = min(int(_U.get("compare_k", 8)), COMPARE_MAX_K)
MODELS_POLL_MS = int(_U.get("models_poll_ms", 30_000))
EXAMPLES = [str(q) for q in _U.get("examples") or []]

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


# ---------- cấu hình cho giao diện ----------
class UiConfig(_Model):
    search_k: int = Field(description="số ảnh mỗi lần tìm ở trang Tìm kiếm (config/app.yaml ui.search_k)")
    compare_k: int = Field(description="số ảnh mỗi cột ở trang So sánh")
    max_k: int = Field(description="k tối đa của POST /api/search")
    compare_max_k: int = Field(description="k tối đa của POST /api/search/compare")
    compare_max_models: int = Field(description="số model tối đa khi so sánh")
    query_max_len: int = Field(description="độ dài câu truy vấn tối đa")
    models_poll_ms: int = Field(description="chu kỳ hỏi lại GET /api/models khi có model đang nạp")
    examples: list[str] = Field(description="câu mẫu hiện khi chưa nhập gì")


# ---------- tìm kiếm ----------
class SearchRequest(_Model):
    model_config = ConfigDict(protected_namespaces=(), extra="forbid", json_schema_extra={
        "examples": [{"query": "hai con chó chạy trên bãi biển", "model": "vit_trf", "k": 12, "split": None}]})

    query: Query
    model: str = Field(description="mã model, lấy từ GET /api/models")
    k: int = Field(SEARCH_K, ge=1, le=MAX_K)
    split: Split | None = Field(None, description="chỉ tìm trong 1 split; null = toàn bộ kho")
    rerank: bool | None = Field(None, description="false = tắt xếp lại bằng cross-encoder cho request này; null / true = theo server "
                                                 "(server không cấu hình reranker thì không rerank)")


class SearchResult(_Model):
    rank: int
    image_id: int
    score: float = Field(description="điểm xếp hạng: rerank_score nếu có rerank, không thì dense_score; "
                                     "chỉ so được trong cùng 1 model")
    dense_score: float = Field(description="cosine giữa câu truy vấn và caption khớp nhất của ảnh")
    rerank_score: float | None = Field(None, description="điểm cross-encoder (0..1); null khi không rerank")
    caption: str = Field(description="caption model này sinh cho ảnh")
    matched_caption: str | None = Field(None, description="caption khớp truy vấn nhất (ảnh có nhiều caption); "
                                                          "null khi ảnh chỉ có 1 caption")
    split: str
    source: str
    image_url: str
    thumb_url: str


class SearchLatency(_Model):
    encode: float
    search: float
    rerank: float = 0.0
    total: float


class SearchResponse(_Model):
    request_id: str
    query: str
    model: str
    model_label: str
    text_encoder: str
    reranker: str | None = Field(None, description="cross-encoder đã dùng; null = không rerank")
    k: int
    coverage: float
    results: list[SearchResult]
    latency_ms: SearchLatency


# ---------- so sánh nhiều model ----------
class CompareRequest(_Model):
    model_config = ConfigDict(protected_namespaces=(), extra="forbid", json_schema_extra={
        "examples": [{"query": "hai con chó chạy trên bãi biển", "models": ["vit_trf", "cnn_trf", "cnn_lstm", "qwen"],
                      "k": 8, "split": None}]})

    query: Query
    models: list[str] = Field(default_factory=list, max_length=COMPARE_MAX_MODELS,
                              description="1–6 mã khác nhau, giữ thứ tự cột; bỏ trống = mọi model tìm được, trừ tham chiếu")
    k: int = Field(COMPARE_K, ge=1, le=COMPARE_MAX_K)
    split: Split | None = None
    rerank: bool | None = Field(None, description="false = tắt xếp lại bằng cross-encoder cho request này; null / true = theo server "
                                                 "(server không cấu hình reranker thì không rerank)")

    @field_validator("models")
    @classmethod
    def _unique(cls, v):
        if len(set(v)) != len(v):
            raise ValueError("mã model bị trùng")
        return v


class CompareLatency(_Model):
    encode: float
    search: float
    rerank: float = 0.0


class CompareColumn(_Model):
    model: str
    model_label: str
    coverage: float
    results: list[SearchResult]
    latency_ms: CompareLatency | None = Field(description="null khi cột lỗi")
    error: ErrorInfo | None = Field(description="lỗi riêng của cột (vd MODEL_NOT_READY); các cột khác vẫn có kết quả")


class CompareTotal(_Model):
    total: float


class CompareResponse(_Model):
    request_id: str
    query: str
    k: int
    columns: list[CompareColumn]
    latency_ms: CompareTotal


# ---------- ảnh ----------
class ImageMeta(_Model):
    image_id: int
    split: str
    source: str
    references: list[str] = Field(description="các caption người viết cho ảnh")
