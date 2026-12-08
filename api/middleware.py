import logging
import re
import uuid

from fastapi import FastAPI, Request

from api.errors import error_response

log = logging.getLogger("api")
RID_RE = re.compile(r"[A-Za-z0-9._-]{1,64}")


def install(app: FastAPI):
    # Gắn HTTP middleware tạo request_id và bắt các lỗi hệ thống không lường trước
    @app.middleware("http")
    async def request_context(request: Request, call_next):
        # Tạo hoặc kế thừa X-Request-ID cho mỗi request, bắt ngoại lệ 500 và gắn header trả về
        incoming = request.headers.get("x-request-id", "")
        rid = incoming if RID_RE.fullmatch(incoming) else uuid.uuid4().hex[:16]
        request.state.request_id = rid
        try:
            response = await call_next(request)
        except Exception:
            log.exception("lỗi không lường trước | request_id=%s %s %s", rid, request.method, request.url.path)
            response = error_response(500, "INTERNAL_ERROR", "Lỗi hệ thống. Báo lại kèm request_id.", None, rid)
        response.headers["X-Request-ID"] = rid
        return response
