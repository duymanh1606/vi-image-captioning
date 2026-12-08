import os
from dataclasses import dataclass

from retrieval import paths, settings
from retrieval.search import RERANK_TOP
from retrieval.text_encoder import DEFAULT_TEXT_ENCODER

_A = settings.section("api")


def _off(v):
    # Kiểm tra giá trị cấu hình có mang nghĩa tắt (rỗng, none, off, 0, false) hay không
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
        # Trả về đường dẫn thư mục chứa file tiến độ index của các collection
        return self.status_dir or os.path.join(self.db, "status")

    @classmethod
    def from_env(cls, env=None) -> "Settings":
        # Tạo Settings bằng cách ưu tiên ghi đè giá trị từ các biến môi trường VIC_*
        env = os.environ if env is None else env
        d = cls()

        def get(name, default):
            # Lấy biến môi trường VIC_<name> nếu không rỗng, ngược lại giữ giá trị mặc định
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
            reranker=(None if _off(env["VIC_RERANKER"]) else env["VIC_RERANKER"]) if env.get("VIC_RERANKER") else d.reranker,
            rerank_top=int(get("RERANK_TOP", d.rerank_top)),
        )
