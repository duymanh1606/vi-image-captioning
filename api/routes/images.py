"""Ảnh theo image_id (không theo tên file: không lộ đường dẫn, không path traversal). Nội dung của 1 image_id không bao
giờ đổi -> cache 1 năm, immutable."""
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
    return FileResponse(get_service(request).image_path(image_id), media_type="image/jpeg", headers=CACHE)


@router.get("/{image_id}/thumb", response_class=FileResponse, responses=errors(404, 422),
            summary="Ảnh thu nhỏ (WebP, cạnh dài 256 px)")
def thumb(image_id: int, request: Request):
    svc = get_service(request)
    src = svc.image_path(image_id)
    path = thumb_path(svc.settings.thumb_dir, image_id)
    if path.is_file():
        return FileResponse(path, media_type="image/webp", headers=CACHE)
    data = make_thumbnail(src)                       # chưa chạy python -m api.thumbnails: tạo tại chỗ
    try:
        write_atomic(path, data)
        log.warning("thiếu ảnh thu nhỏ %s, đã tạo tại chỗ (chạy python -m api.thumbnails để tạo trước)", image_id)
    except OSError as e:                             # thư mục chỉ đọc (vd volume :ro trong Docker): trả luôn, không lưu
        log.warning("thiếu ảnh thu nhỏ %s, không lưu được: %r", image_id, e)
    return Response(data, media_type="image/webp", headers=CACHE)


@router.get("/{image_id}/meta", response_model=ImageMeta, responses=errors(404, 422),
            summary="Split, nguồn và các caption người viết của ảnh")
def meta(image_id: int, request: Request):
    return get_service(request).meta(image_id)
