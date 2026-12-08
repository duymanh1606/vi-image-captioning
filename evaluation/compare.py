import argparse
import json
from pathlib import Path

from retrieval.paths import CHECKPOINTS

COLS = ["BLEU-1", "BLEU-4", "CIDEr"]


def collect(root, split):
    # Quét mọi file metrics_<split>_beam*.json dưới root và sắp xếp giảm dần theo CIDEr
    rows = []
    for f in sorted(Path(root).rglob(f"metrics_{split}_beam*.json")):
        m = json.load(open(f))
        rows.append({"run": str(f.parent.relative_to(root)) or ".", "model": m.get("model_version", "?"),
                     "encoder": m.get("encoder", "?"), "beam": m.get("beam", "?"), **{c: m.get(c) for c in COLS}})
    return sorted(rows, key=lambda r: -(r["CIDEr"] or 0))


def to_markdown(rows):
    # Định dạng danh sách kết quả thành bảng Markdown để in hoặc ghi ra file
    head = ["run", "model", "encoder", "beam", *COLS]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join([" :-- "] * 4 + [" --: "] * len(COLS)) + "|"]
    lines += ["| " + " | ".join(str(r[h]) for h in head) + " |" for r in rows]
    return "\n".join(lines)


def main():
    # Đọc tham số CLI, tổng hợp bảng so sánh các mô hình và lưu ra file nếu có --out
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default=CHECKPOINTS)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", help="ghi bảng markdown ra file")
    a = ap.parse_args()
    rows = collect(a.root, a.split)
    if not rows:
        print(f"Không thấy metrics_{a.split}_beam*.json trong {a.root}. Chạy training.train --eval_only trước.")
        return
    table = to_markdown(rows)
    print(table)
    if a.out:
        Path(a.out).write_text(table + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
