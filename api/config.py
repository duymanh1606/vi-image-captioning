"""Cấu hình tầng API, đọc từ biến môi trường VIC_* (docs/PLAN_C_api.md mục 4.3).

    VIC_DB              thư mục Qdrant local (dev)                          mặc định storage/vector_db/qdrant
    VIC_QDRANT_URL      URL Qdrant server; có thì bỏ qua VIC_DB             mặc định trống
    VIC_STATUS_DIR      file tiến độ retrieval.index ghi ra                  mặc định <VIC_DB>/status
    VIC_DATA_DIR        captions_*.json + images/                            mặc định storage/datasets/merged_clean
    VIC_THUMB_DIR       ảnh thu nhỏ <image_id>.webp                          mặc định storage/cache/thumbs
    VIC_WEB_DIR         bản build của giao diện; không có thì chỉ chạy API   mặc định web/dist
    VIC_TEXT_ENCODER    encoder ưu tiên khi 1 model có nhiều collection      mặc định BAAI/bge-m3
    VIC_DEFAULT_MODEL   model chọn sẵn trên giao diện                        mặc định vit_trf
    VIC_HIDDEN_MODELS   mã cổng ẩn khỏi API, cách nhau bởi dấu phẩy          mặc định trống
    VIC_PORTS_TTL_S     sau bao nhiêu giây đọc lại trạng thái cổng            mặc định 30
    VIC_RERANKER        cross-encoder xếp lại top ứng viên, vd               mặc định trống = tắt
                        BAAI/bge-reranker-v2-m3. Đo trên test: làm GIẢM recall (results/retrieval/) nên để tắt.
                        Bật rồi thì request tắt riêng được bằng "rerank": false
    VIC_RERANK_TOP      số ứng viên đưa vào reranker                         mặc định 50
"""
import os
from dataclasses import dataclass

from retrieval import paths
from retrieval.search import RERANK_TOP
from retrieval.text_encoder import DEFAULT_TEXT_ENCODER


@dataclass(frozen=True)
class Settings:
    db: str = paths.DB
    qdrant_url: str | None = None
    status_dir: str | None = None
    data_dir: str = paths.DATA_DIR
    thumb_dir: str = paths.THUMB_DIR
    web_dir: str = "web/dist"
    text_encoder: str = DEFAULT_TEXT_ENCODER
    default_model: str = "vit_trf"
    hidden_models: tuple[str, ...] = ()
    ports_ttl_s: float = 30.0
    reranker: str | None = None
    rerank_top: int = RERANK_TOP

    @property
    def status_path(self) -> str:
        """Retriever mặc định lấy <db>/status kể cả khi dùng server -> luôn truyền tường minh."""
        return self.status_dir or os.path.join(self.db, "status")

    @classmethod
    def from_env(cls, env=None) -> "Settings":
        env = os.environ if env is None else env
        d = cls()

        def get(name, default):
            return env.get(f"VIC_{name}") or default

        return cls(
            db=get("DB", d.db),
            qdrant_url=get("QDRANT_URL", None),
            status_dir=get("STATUS_DIR", None),
            data_dir=get("DATA_DIR", d.data_dir),
            thumb_dir=get("THUMB_DIR", d.thumb_dir),
            web_dir=get("WEB_DIR", d.web_dir),
            text_encoder=get("TEXT_ENCODER", d.text_encoder),
            default_model=get("DEFAULT_MODEL", d.default_model),
            hidden_models=tuple(m.strip() for m in get("HIDDEN_MODELS", "").split(",") if m.strip()),
            ports_ttl_s=float(get("PORTS_TTL_S", d.ports_ttl_s)),
            reranker=None if get("RERANKER", "none").lower() in ("none", "off", "0") else get("RERANKER", None),
            rerank_top=int(get("RERANK_TOP", d.rerank_top)),
        )
