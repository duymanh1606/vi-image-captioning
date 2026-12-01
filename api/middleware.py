"""request_id cho mọi request: lấy từ header X-Request-ID nếu hợp lệ, không thì tự sinh. Trả lại trong header của mọi
response và trong body của mọi lỗi. Lỗi không lường trước -> 500 INTERNAL_ERROR kèm request_id để tra log."""
import logging
import re
import uuid

from fastapi import FastAPI, Request

from api.errors import error_response

log = logging.getLogger("api")
RID_RE = re.compile(r"[A-Za-z0-9._-]{1,64}")


def install(app: FastAPI):
    @app.middleware("http")
    async def request_context(request: Request, call_next):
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
