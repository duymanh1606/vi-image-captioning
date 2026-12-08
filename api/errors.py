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
        # Lưu HTTP status, mã lỗi chuẩn, thông báo và chi tiết lỗi của API
        super().__init__(message)
        self.status, self.code, self.message, self.details = status, code, message, details


def unknown_model(model, valid):
    # Tạo lỗi 400 UNKNOWN_MODEL kèm danh sách mã model hợp lệ
    return ApiError(400, "UNKNOWN_MODEL", f"Không có model {model!r}.", {"model": model, "valid": list(valid)})


def model_not_ready(model, port, searchable):
    # Tạo lỗi 409 MODEL_NOT_READY khi cổng chưa mở hoặc đang nạp dữ liệu
    state = port["state"]
    return ApiError(409, "MODEL_NOT_READY",
                    f"Model {port['label']} chưa sẵn sàng: {STATE_TEXT.get(state, state)}.",
                    {"model": model, "state": state, "searchable": list(searchable)})


def image_not_found(image_id):
    # Tạo lỗi 404 IMAGE_NOT_FOUND khi không tìm thấy image_id hoặc file ảnh
    return ApiError(404, "IMAGE_NOT_FOUND", f"Không có ảnh {image_id}.", {"image_id": image_id})


def unavailable(message):
    # Tạo lỗi 503 SEARCH_UNAVAILABLE khi dịch vụ tìm kiếm hoặc vector DB chưa sẵn sàng
    return ApiError(503, "SEARCH_UNAVAILABLE", message)


def request_id(request: Request):
    # Lấy request_id đã gắn vào request.state bởi middleware
    return getattr(request.state, "request_id", None)


def error_response(status, code, message, details=None, rid=None):
    # Đóng gói phản hồi JSON lỗi theo định dạng thống nhất kèm request_id
    return JSONResponse(status_code=status,
                        content={"error": {"code": code, "message": message, "details": details}, "request_id": rid})


def install(app: FastAPI):
    # Đăng ký các exception handler toàn cục để chuẩn hoá mọi lỗi API về ErrorBody
    @app.exception_handler(ApiError)
    async def _api_error(request: Request, exc: ApiError):
        # Chuyển ngoại lệ ApiError thành JSONResponse tương ứng
        return error_response(exc.status, exc.code, exc.message, exc.details, request_id(request))

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError):
        # Rút gọn lỗi validate đầu vào của Pydantic thành phản hồi 422 VALIDATION_ERROR
        details = [{"field": ".".join(str(p) for p in e["loc"][1:]) or str(e["loc"][0]), "message": e["msg"],
                    "type": e["type"]} for e in exc.errors()]
        return error_response(422, "VALIDATION_ERROR", "Tham số không hợp lệ.", details, request_id(request))

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException):
        # Chuẩn hoá các lỗi HTTP mặc định (404, 405...) sang cấu trúc ErrorBody chung
        code = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}.get(exc.status_code, "HTTP_ERROR")
        return error_response(exc.status_code, code, str(exc.detail), None, request_id(request))
