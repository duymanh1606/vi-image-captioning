"""Mã lỗi thống nhất cho mọi endpoint (docs/PLAN_C_api.md mục 3.5).

    {"error": {"code": "MODEL_NOT_READY", "message": "...", "details": {...}}, "request_id": "..."}

    422 VALIDATION_ERROR    thiếu trường, query rỗng / quá dài, k ngoài khoảng, split sai
    400 UNKNOWN_MODEL       mã model không có trong danh sách cổng
    409 MODEL_NOT_READY     cổng closed / indexing / misconfigured
    404 IMAGE_NOT_FOUND     image_id không có trong kho
    404 NOT_FOUND           đường dẫn không tồn tại
    503 SEARCH_UNAVAILABLE  không kết nối được vector DB, hệ thống đang khởi động
    500 INTERNAL_ERROR      lỗi khác (middleware.py), tra log bằng request_id
"""
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

STATE_TEXT = {
    "closed": "chưa có dữ liệu",
    "indexing": "đang nạp dữ liệu",
    "misconfigured": "lỗi cấu hình (encoder và collection lệch số chiều)",
}


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, details=None):
        super().__init__(message)
        self.status, self.code, self.message, self.details = status, code, message, details


def unknown_model(model, valid):
    return ApiError(400, "UNKNOWN_MODEL", f"Không có model {model!r}.", {"model": model, "valid": list(valid)})


def model_not_ready(model, port, searchable):
    state = port["state"]
    return ApiError(409, "MODEL_NOT_READY",
                    f"Model {port['label']} chưa sẵn sàng: {STATE_TEXT.get(state, state)}.",
                    {"model": model, "state": state, "searchable": list(searchable)})


def image_not_found(image_id):
    return ApiError(404, "IMAGE_NOT_FOUND", f"Không có ảnh {image_id}.", {"image_id": image_id})


def unavailable(message):
    return ApiError(503, "SEARCH_UNAVAILABLE", message)


def request_id(request: Request):
    return getattr(request.state, "request_id", None)


def error_response(status, code, message, details=None, rid=None):
    return JSONResponse(status_code=status,
                        content={"error": {"code": code, "message": message, "details": details}, "request_id": rid})


def install(app: FastAPI):
    @app.exception_handler(ApiError)
    async def _api_error(request: Request, exc: ApiError):
        return error_response(exc.status, exc.code, exc.message, exc.details, request_id(request))

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError):
        details = [{"field": ".".join(str(p) for p in e["loc"][1:]) or str(e["loc"][0]), "message": e["msg"],
                    "type": e["type"]} for e in exc.errors()]
        return error_response(422, "VALIDATION_ERROR", "Tham số không hợp lệ.", details, request_id(request))

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException):
        code = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}.get(exc.status_code, "HTTP_ERROR")
        return error_response(exc.status_code, code, str(exc.detail), None, request_id(request))
