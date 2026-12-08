import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

log = logging.getLogger("api")
IMMUTABLE = {"Cache-Control": "public, max-age=31536000, immutable"}
NO_CACHE = {"Cache-Control": "no-cache"}


def install(app: FastAPI, web_dir):
    # Gắn route catch-all phục vụ bản build frontend SPA nếu web_dir/index.html tồn tại
    root = Path(web_dir).resolve()
    index = root / "index.html"
    if not index.is_file():
        log.info("không có %s: chỉ chạy API (cd web && npm run build để có giao diện)", index)
        return

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        # Trả file tĩnh an toàn trong web_dir hoặc fallback về index.html cho định tuyến phía client
        if path == "api" or path.startswith("api/"):
            raise HTTPException(404, "Not Found")
        if path:
            f = (root / path).resolve()
            if f.is_relative_to(root) and f.is_file():
                return FileResponse(f, headers=IMMUTABLE if path.startswith("assets/") else NO_CACHE)
        return FileResponse(index, headers=NO_CACHE)
