"""Danh sách cổng của tầng chỉ mục & truy hồi: mỗi mô hình captioning là một cổng (= một collection trong vector DB).

Mọi cổng được KHAI BÁO trước ở config/models.yaml (-> PORTS), kể cả mô hình chưa chạy. Trạng thái tự suy ra từ vector DB và file tiến độ
của retrieval.index, không ai phải sửa tay:

    closed     đã khai báo, chưa có collection (chưa nhập caption / chưa index)
    indexing   retrieval.index đang nạp (<db>/status/<collection>.json có state "running", cập nhật gần đây)
    partial    tìm được, nhưng chưa phủ hết ảnh (vd chỉ nhập 789 ảnh test, hoặc index bị ngắt giữa chừng)
    open       tìm được trên toàn bộ ảnh

Mở một cổng = 2 lệnh, không sửa code:
    python -m retrieval.captions import <file dự đoán> --model <mã>     # hoặc retrieval.caption_corpus (GPU)
    python -m retrieval.index --model <mã>
Thêm một mô hình mới = thêm 1 mục vào config/models.yaml. Mã không có trong PORTS bị từ chối ở import / index / evaluate / search,
để gõ nhầm (vd "vit-trf") không lặng lẽ tạo ra một cổng mới.

    python -m retrieval.registry                          # bảng trạng thái mọi cổng trong storage/vector_db/qdrant
    python -m retrieval.registry --url http://localhost:6333
"""
import json
from datetime import datetime, timezone
from pathlib import Path

from functools import lru_cache

from retrieval import settings
from retrieval.paths import DATA_DIR, DB

_R = settings.section("retrieval")
STALE_S = int(_R.get("stale_s", 600))   # "running" không cập nhật quá lâu = tiến trình index đã chết (Kaggle hết giờ, kill)

# mã model (dùng trong tên collection, tham số model của API C) -> tên hiển thị trên giao diện; thứ tự = config/models.yaml
PORTS = {p["code"]: p["label"] for p in settings.ports()}
PIPELINE_MODELS = [p["code"] for p in settings.ports() if p["pipeline"]]
SEARCHABLE = ("partial", "open")


class UnknownPortError(ValueError):
    """Mã model không có trong PORTS (API C: 400)."""


class PortClosedError(ValueError):
    """Cổng đã khai báo nhưng chưa tìm được (API C: 400, hoặc 409 nếu muốn phân biệt)."""


def check_port(code):
    if code not in PORTS:
        raise UnknownPortError(f"mã model {code!r} không có trong danh sách cổng {sorted(PORTS)}: "
                               f"gõ nhầm, hoặc thêm 1 mục vào config/models.yaml")
    return code


def read_status(status_dir, collection):
    """File tiến độ retrieval.index ghi ra, None nếu không có / đang ghi dở."""
    if not status_dir:
        return None
    try:
        return json.loads((Path(status_dir) / f"{collection}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def is_running(status, now=None):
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
    """Tổng số ảnh của kho (đếm từ captions_*.json); không đọc được thì lấy retrieval.total_images_fallback."""
    from retrieval.captions import load_images          # import muộn: captions import registry
    try:
        return len(load_images(data_dir))
    except (OSError, ValueError, KeyError):
        return int(_R.get("total_images_fallback", 0))


def port_state(count, status=None, total=None):
    total = total_images() if total is None else total
    if is_running(status):
        return "indexing"
    if not count:
        return "closed"
    return "open" if count >= total else "partial"


def main():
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
