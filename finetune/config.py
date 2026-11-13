from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config.yaml"


def load_config(path=DEFAULT_CONFIG, section=None):
    """Đọc config.yaml. `section` = 'preprocess' / 'data' / 'model' / 'train' / 'eval' để lấy một mục."""
    path = Path(path)
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return (cfg.get(section) or {}) if section else cfg
