"""Phục vụ bản build của giao diện (web/dist) cùng origin với API (docs/PLAN_C_api.md mục 3.1, 5.6).

    /assets/*            file tĩnh Vite sinh ra, tên có hash -> cache 1 năm
    file khác có thật    vd /favicon.svg
    mọi đường dẫn khác   index.html: React Router tự xử lý /, /compare, ...
    /api/*               không bao giờ trả giao diện: đường dẫn API sai vẫn là 404 NOT_FOUND dạng JSON

Không có thư mục build (chưa chạy npm run build) thì chỉ chạy API.
"""
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

log = logging.getLogger("api")
IMMUTABLE = {"Cache-Control": "public, max-age=31536000, immutable"}
NO_CACHE = {"Cache-Control": "no-cache"}


def install(app: FastAPI, web_dir):
    root = Path(web_dir).resolve()
    index = root / "index.html"
    if not index.is_file():
        log.info("không có %s: chỉ chạy API (cd web && npm run build để có giao diện)", index)
        return

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path == "api" or path.startswith("api/"):
            raise HTTPException(404, "Not Found")
        if path:
            f = (root / path).resolve()
            if f.is_relative_to(root) and f.is_file():
                return FileResponse(f, headers=IMMUTABLE if path.startswith("assets/") else NO_CACHE)
        return FileResponse(index, headers=NO_CACHE)
