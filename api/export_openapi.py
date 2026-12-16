"""Xuất đặc tả OpenAPI của API ra docs/openapi.json (frontend sinh kiểu dữ liệu từ file này)."""
import argparse
import json
from pathlib import Path

from api.config import Settings
from api.main import create_app


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="docs/openapi.json")
    a = ap.parse_args()
    spec = create_app(Settings()).openapi()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(spec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(spec['paths'])} đường dẫn -> {out}")


if __name__ == "__main__":
    main()
