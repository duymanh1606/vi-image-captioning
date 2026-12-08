import logging

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, Response

from api.routes import errors
from api.schemas import ImageMeta
from api.service import get_service
from api.thumbnails import make_thumbnail, thumb_path, write_atomic

router = APIRouter(prefix="/api/images", tags=["ảnh"])
log = logging.getLogger("api")
CACHE = {"Cache-Control": "public, max-age=31536000, immutable"}


@router.get("/{image_id}", response_class=FileResponse, responses=errors(404, 422),
            summary="Ảnh gốc (cạnh dài 448 px)")
def image(image_id: int, request: Request):
    # Phục vụ file ảnh JPEG gốc theo image_id kèm header cache dài hạn
    return FileResponse(get_service(request).image_path(image_id), media_type="image/jpeg", headers=CACHE)


@router.get("/{image_id}/thumb", response_class=FileResponse, responses=errors(404, 422),
            summary="Ảnh thu nhỏ (WebP, cạnh dài 256 px)")
def thumb(image_id: int, request: Request):
    # Trả ảnh thu nhỏ WebP từ cache đĩa, hoặc tạo tại chỗ và lưu atomic nếu chưa có
    svc = get_service(request)
    src = svc.image_path(image_id)
    path = thumb_path(svc.settings.thumb_dir, image_id)
    if path.is_file():
        return FileResponse(path, media_type="image/webp", headers=CACHE)
    data = make_thumbnail(src)
    try:
        write_atomic(path, data)
        log.warning("thiếu ảnh thu nhỏ %s, đã tạo tại chỗ (chạy python -m api.thumbnails để tạo trước)", image_id)
    except OSError as e:
        log.warning("thiếu ảnh thu nhỏ %s, không lưu được: %r", image_id, e)
    return Response(data, media_type="image/webp", headers=CACHE)


@router.get("/{image_id}/meta", response_model=ImageMeta, responses=errors(404, 422),
            summary="Split, nguồn và các caption người viết của ảnh")
def meta(image_id: int, request: Request):
    # Trả thông tin split, nguồn gốc và toàn bộ caption người viết tham chiếu của ảnh
    return get_service(request).meta(image_id)
