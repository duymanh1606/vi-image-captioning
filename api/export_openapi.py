"""Xuất đặc tả OpenAPI của API ra file (frontend sinh kiểu dữ liệu từ file này, xem docs/PLAN_C_api.md mục 5.6).

    python -m api.export_openapi                     # -> docs/openapi.json
"""
import argparse
import json
from pathlib import Path

from api.config import Settings
from api.main import create_app


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="docs/openapi.json")
    a = ap.parse_args()
    spec = create_app(Settings()).openapi()          # không chạy lifespan -> không mở DB
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(spec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(spec['paths'])} đường dẫn -> {out}")


if __name__ == "__main__":
    main()
