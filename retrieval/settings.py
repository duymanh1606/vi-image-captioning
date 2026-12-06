"""Đọc cấu hình từ thư mục config/ (YAML). Code chỉ lấy giá trị qua module này, không ghi cứng.

    config/app.yaml        API, giới hạn request, giao diện, retrieval, ảnh thu nhỏ
    config/models.yaml     danh sách cổng model (retrieval.registry.PORTS)
    config/train/*.yaml    bộ tham số cho training.train --config

Thư mục config: VIC_CONFIG_DIR, mặc định <gốc repo>/config (Docker: /app/config).
Thứ tự ưu tiên: biến môi trường VIC_* > file YAML. Tham số dòng lệnh của từng script ghi đè cả hai.
"""
import os
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def config_dir() -> Path:
    return Path(os.environ.get("VIC_CONFIG_DIR") or ROOT / "config")


def load_yaml(path):
    import yaml
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"không thấy file cấu hình {path} (đặt VIC_CONFIG_DIR nếu config/ ở chỗ khác)")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@lru_cache(maxsize=None)
def load(name) -> dict:
    """config/<name>.yaml, đọc 1 lần mỗi process."""
    return load_yaml(config_dir() / f"{name}.yaml")


def app() -> dict:
    return load("app")


def section(name) -> dict:
    return app().get(name) or {}


def ports() -> list[dict]:
    """[{"code", "label", "pipeline"}] theo thứ tự trong config/models.yaml."""
    out = load("models").get("ports") or []
    codes = [p["code"] for p in out]
    if len(codes) != len(set(codes)):
        raise ValueError(f"config/models.yaml: mã model bị trùng {sorted(c for c in codes if codes.count(c) > 1)}")
    return [{"code": p["code"], "label": p.get("label") or p["code"], "pipeline": bool(p.get("pipeline", True))}
            for p in out]
