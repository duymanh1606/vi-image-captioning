"""Cấu hình tầng API. Giá trị mặc định ở config/app.yaml (mục api, retrieval); biến môi trường VIC_* ghi đè:

    VIC_DB              thư mục Qdrant local (dev)                          api.db       (null = storage/vector_db/qdrant)
    VIC_QDRANT_URL      URL Qdrant server; có thì bỏ qua VIC_DB             api.qdrant_url
    VIC_STATUS_DIR      file tiến độ retrieval.index ghi ra                  api.status_dir (null = <db>/status)
    VIC_DATA_DIR        captions_*.json + images/                            api.data_dir (null = storage/datasets/merged_clean)
    VIC_THUMB_DIR       ảnh thu nhỏ <image_id>.webp                          api.thumb_dir (null = storage/cache/thumbs)
    VIC_WEB_DIR         bản build của giao diện; không có thì chỉ chạy API   api.web_dir
    VIC_TEXT_ENCODER    encoder ưu tiên khi 1 model có nhiều collection      retrieval.text_encoder
    VIC_DEFAULT_MODEL   model chọn sẵn trên giao diện                        api.default_model
    VIC_HIDDEN_MODELS   mã cổng ẩn khỏi API, cách nhau bởi dấu phẩy          api.hidden_models
    VIC_PORTS_TTL_S     sau bao nhiêu giây đọc lại trạng thái cổng            api.ports_ttl_s
    VIC_RERANKER        cross-encoder xếp lại top ứng viên; none = tắt       api.reranker
                        Đo trên test: làm GIẢM recall (results/retrieval/) nên để tắt.
                        Bật rồi thì request tắt riêng được bằng "rerank": false
    VIC_RERANK_TOP      số ứng viên đưa vào reranker                         retrieval.rerank_top
"""
import os
from dataclasses import dataclass

from retrieval import paths, settings
from retrieval.search import RERANK_TOP
from retrieval.text_encoder import DEFAULT_TEXT_ENCODER

_A = settings.section("api")


def _off(v):
    return v is None or str(v).strip().lower() in ("", "none", "off", "0", "false")


@dataclass(frozen=True)
class Settings:
    db: str = _A.get("db") or paths.DB
    qdrant_url: str | None = _A.get("qdrant_url") or None
    status_dir: str | None = _A.get("status_dir") or None
    data_dir: str = _A.get("data_dir") or paths.DATA_DIR
    thumb_dir: str = _A.get("thumb_dir") or paths.THUMB_DIR
    web_dir: str = _A.get("web_dir") or "web/dist"
    text_encoder: str = DEFAULT_TEXT_ENCODER
    default_model: str = _A.get("default_model") or "vit_trf"
    hidden_models: tuple[str, ...] = tuple(_A.get("hidden_models") or ())
    ports_ttl_s: float = float(_A.get("ports_ttl_s", 30))
    reranker: str | None = None if _off(_A.get("reranker")) else _A["reranker"]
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
            qdrant_url=get("QDRANT_URL", d.qdrant_url),
            status_dir=get("STATUS_DIR", d.status_dir),
            data_dir=get("DATA_DIR", d.data_dir),
            thumb_dir=get("THUMB_DIR", d.thumb_dir),
            web_dir=get("WEB_DIR", d.web_dir),
            text_encoder=get("TEXT_ENCODER", d.text_encoder),
            default_model=get("DEFAULT_MODEL", d.default_model),
            hidden_models=tuple(m.strip() for m in env["VIC_HIDDEN_MODELS"].split(",") if m.strip())
            if env.get("VIC_HIDDEN_MODELS") else d.hidden_models,
            ports_ttl_s=float(get("PORTS_TTL_S", d.ports_ttl_s)),
            # rỗng / không đặt = theo config/app.yaml; "none" = tắt
            reranker=(None if _off(env["VIC_RERANKER"]) else env["VIC_RERANKER"]) if env.get("VIC_RERANKER") else d.reranker,
            rerank_top=int(get("RERANK_TOP", d.rerank_top)),
        )
