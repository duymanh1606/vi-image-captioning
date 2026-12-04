"""Ứng dụng FastAPI. Chạy từ thư mục gốc repo:

    uvicorn api.main:app --port 8000                  # tài liệu tự sinh: http://localhost:8000/docs
    VIC_DB=vector_db VIC_TEXT_ENCODER=hash uvicorn api.main:app --reload

Qdrant local chỉ cho 1 process mở thư mục DB: đang chạy API thì không chạy được retrieval.index (và ngược lại),
trừ khi dùng Qdrant server (VIC_QDRANT_URL). Cấu hình: api/config.py.
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from api import errors, middleware, web
from api.config import Settings
from api.routes import health, images, models, search
from api.service import SearchService

log = logging.getLogger("api")

DESCRIPTION = """Tìm ảnh bằng câu tiếng Việt, chọn được từng model captioning.

Luồng: `GET /api/models` (dựng bộ chọn model) → `POST /api/search` (1 model) hoặc `POST /api/search/compare`
(nhiều model, mỗi model 1 cột) → hiện `thumb_url` của từng kết quả.
Mọi lỗi có dạng `{"error": {"code", "message", "details"}, "request_id"}`; xem docs/PLAN_C_api.md mục 3.5."""


def setup_logging():
    if not log.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s [api] %(message)s"))
        log.addHandler(h)
        log.setLevel(logging.INFO)
        log.propagate = False


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        setup_logging()
        try:
            svc = SearchService(settings)
        except RuntimeError as e:
            if "already accessed" in str(e):
                log.error("thư mục DB %s đang bị process khác mở (vd retrieval.index). Dừng process đó, "
                          "hoặc dùng Qdrant server (VIC_QDRANT_URL).", settings.db)
            raise
        app.state.service = svc
        svc.start_warmup()
        try:
            yield
        finally:
            app.state.service = None
            svc.close()

    app = FastAPI(title="Tìm ảnh bằng câu tiếng Việt", version="0.1.0", description=DESCRIPTION, lifespan=lifespan)
    app.state.settings = settings
    app.state.service = None
    middleware.install(app)
    errors.install(app)
    for r in (health, models, search, images):
        app.include_router(r.router)
    web.install(app, settings.web_dir)              # sau cùng: route bắt mọi đường dẫn không phải /api
    return app


app = create_app()
