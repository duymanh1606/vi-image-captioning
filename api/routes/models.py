from fastapi import APIRouter, Request

from api.routes import errors
from api.schemas import ModelsResponse
from api.service import get_service

router = APIRouter(prefix="/api", tags=["model"])


@router.get("/models", response_model=ModelsResponse, responses=errors(503),
            summary="Mọi model + trạng thái, để dựng bộ chọn model",
            description="Thứ tự theo khai báo trong retrieval/registry.py. Chỉ chọn được model có searchable = true "
                        "(state partial hoặc open). Trạng thái đọc lại sau mỗi VIC_PORTS_TTL_S giây.")
def models(request: Request):
    # Trả danh sách tất cả cổng mô hình kèm trạng thái và model mặc định
    items, default = get_service(request).models()
    return {"default_model": default, "models": items}
