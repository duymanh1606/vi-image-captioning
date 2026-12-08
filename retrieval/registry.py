import json
from datetime import datetime, timezone
from pathlib import Path

from functools import lru_cache

from retrieval import settings
from retrieval.paths import DATA_DIR, DB

_R = settings.section("retrieval")
STALE_S = int(_R.get("stale_s", 600))

PORTS = {p["code"]: p["label"] for p in settings.ports()}
PIPELINE_MODELS = [p["code"] for p in settings.ports() if p["pipeline"]]
SEARCHABLE = ("partial", "open")


class UnknownPortError(ValueError):
    pass


class PortClosedError(ValueError):
    pass


def check_port(code):
    # Kiểm tra mã model có nằm trong danh sách PORTS hay không, sai thì báo lỗi
    if code not in PORTS:
        raise UnknownPortError(f"mã model {code!r} không có trong danh sách cổng {sorted(PORTS)}: "
                               f"gõ nhầm, hoặc thêm 1 mục vào config/models.yaml")
    return code


def read_status(status_dir, collection):
    # Đọc file JSON tiến độ index của collection trong status_dir (trả None nếu thiếu/lỗi)
    if not status_dir:
        return None
    try:
        return json.loads((Path(status_dir) / f"{collection}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def is_running(status, now=None):
    # Kiểm tra tiến trình index có đang chạy và mới cập nhật trong ngưỡng STALE_S hay không
    if not status or status.get("state") != "running":
        return False
    try:
        updated = datetime.fromisoformat(status["updated_at"])
    except (KeyError, TypeError, ValueError):
        return False
    now = now or datetime.now(timezone.utc)
    return (now - updated).total_seconds() < STALE_S


@lru_cache(maxsize=None)
def total_images(data_dir=DATA_DIR):
    # Đếm tổng số ảnh của kho dữ liệu (rơi về giá trị dự phòng nếu thiếu file dữ liệu)
    from retrieval.captions import load_images
    try:
        return len(load_images(data_dir))
    except (OSError, ValueError, KeyError):
        return int(_R.get("total_images_fallback", 0))


def port_state(count, status=None, total=None):
    # Suy ra trạng thái cổng (indexing / closed / partial / open) từ số vector và file tiến độ
    total = total_images() if total is None else total
    if is_running(status):
        return "indexing"
    if not count:
        return "closed"
    return "open" if count >= total else "partial"


def main():
    # Chạy CLI in bảng trạng thái hoặc JSON của tất cả cổng mô hình trong DB
    import argparse
    from retrieval import utf8_stdio
    from retrieval.search import Retriever
    utf8_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=DB)
    ap.add_argument("--url")
    ap.add_argument("--json", action="store_true", help="in JSON (như Retriever.ports()) thay cho bảng")
    a = ap.parse_args()
    r = Retriever(a.db, a.url)
    try:
        ports = r.ports()
    finally:
        r.close()
    if a.json:
        print(json.dumps(ports, ensure_ascii=False, indent=1))
        return
    print(f"{'cổng':<14} {'trạng thái':<10} {'ảnh':>11}  text encoder")
    for m, p in ports.items():
        print(f"{m:<14} {p['state']:<10} {p['count']:>5}/{p['total']:<5}  {p['text_encoder'] or '-'}")


if __name__ == "__main__":
    main()
