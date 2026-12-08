from fastapi import APIRouter, Request

from api.errors import unavailable
from api.routes import errors
from api.schemas import Health, Ready
from api.service import get_service

router = APIRouter(prefix="/api", tags=["hệ thống"])


@router.get("/health", response_model=Health, summary="Còn sống không (Docker healthcheck)")
def health():
    # Endpoint liveness trả trạng thái ok để Docker kiểm tra tiến trình còn sống
    return {"status": "ok"}


@router.get("/ready", response_model=Ready, responses=errors(503),
            summary="Sẵn sàng phục vụ: đã warm-up và có ít nhất 1 model tìm được")
def ready(request: Request):
    # Endpoint readiness chỉ trả 200 khi warm-up hoàn tất và có ít nhất 1 model mở
    svc = get_service(request)
    if not svc.ready.is_set():
        raise unavailable("Hệ thống đang khởi động (nạp encoder, đọc trạng thái model).")
    ok = svc.searchable()
    if not ok:
        raise unavailable("Chưa có model nào tìm được: cần nhập caption và index trước (retrieval.index).")
    return {"ready": True, "searchable": ok}
