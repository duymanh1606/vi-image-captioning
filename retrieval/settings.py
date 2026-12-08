import os
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def config_dir() -> Path:
    # Xác định thư mục config, ưu tiên biến môi trường VIC_CONFIG_DIR
    return Path(os.environ.get("VIC_CONFIG_DIR") or ROOT / "config")


def load_yaml(path):
    # Đọc và parse một file cấu hình YAML thành dict
    import yaml
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"không thấy file cấu hình {path} (đặt VIC_CONFIG_DIR nếu config/ ở chỗ khác)")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@lru_cache(maxsize=None)
def load(name) -> dict:
    # Đọc file <name>.yaml trong config_dir và cache kết quả trong bộ nhớ
    return load_yaml(config_dir() / f"{name}.yaml")


def app() -> dict:
    # Trả về toàn bộ cấu hình đọc từ config/app.yaml
    return load("app")


def section(name) -> dict:
    # Lấy một mục cấu hình con theo tên trong app.yaml
    return app().get(name) or {}


def ports() -> list[dict]:
    # Đọc danh sách cổng mô hình từ models.yaml và kiểm tra không có mã bị trùng
    out = load("models").get("ports") or []
    codes = [p["code"] for p in out]
    if len(codes) != len(set(codes)):
        raise ValueError(f"config/models.yaml: mã model bị trùng {sorted(c for c in codes if codes.count(c) > 1)}")
    return [{"code": p["code"], "label": p.get("label") or p["code"], "pipeline": bool(p.get("pipeline", True))}
            for p in out]
