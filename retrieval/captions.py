import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from retrieval import utf8_stdio
from retrieval.paths import DATA_DIR
from retrieval.registry import check_port

CAPTIONS_DIR = "captions"
SPLITS = ("test", "val", "train")
HUMAN = "human"


def check_model_code(model):
    # Kiểm tra mã model chỉ gồm ký tự hợp lệ và không chứa dấu phân cách '__'
    if not re.fullmatch(r"[a-z0-9][a-z0-9_\-]*", model) or "__" in model:
        raise ValueError(f"mã model không hợp lệ: {model!r} (chỉ a-z 0-9 _ -, không có '__')")
    return check_port(model)


def load_images(data_dir=DATA_DIR, splits=SPLITS):
    # Đọc metadata các ảnh từ các file COCO captions_<split>.json thành dict theo image_id
    out = {}
    for s in splits:
        d = json.load(open(Path(data_dir) / f"captions_{s}.json", encoding="utf-8"))
        for im in d["images"]:
            out[im["id"]] = {"image_id": im["id"], "file_name": im["file_name"], "split": s,
                             "source": im.get("source", "")}
    return out


def load_refs(data_dir, split):
    # Đọc danh sách các caption người viết tham chiếu của từng ảnh trong một split
    d = json.load(open(Path(data_dir) / f"captions_{split}.json", encoding="utf-8"))
    refs = defaultdict(list)
    for a in d["annotations"]:
        refs[a["image_id"]].append(a["caption"])
    return dict(refs)


def corpus_path(model, captions_dir=CAPTIONS_DIR):
    # Trả về đường dẫn file corpus captions/<model>.jsonl sau khi kiểm tra mã model
    return Path(captions_dir) / f"{check_model_code(model)}.jsonl"


def read_corpus(path):
    # Đọc toàn bộ dòng JSONL của corpus và khử trùng theo image_id (giữ bản mới nhất)
    path = Path(path)
    if not path.exists():
        return []
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows[r["image_id"]] = r
    return list(rows.values())


def row_captions(r):
    # Lấy danh sách n-best captions của một dòng corpus hoặc rơi về [caption] đơn
    caps = [c for c in (r.get("captions") or []) if c]
    return caps if caps else [r["caption"]]


def write_corpus(path, rows):
    # Ghi danh sách bản ghi corpus ra file JSONL, sắp xếp tăng dần theo image_id
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in sorted(rows, key=lambda r: r["image_id"]):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def parse_predictions(path, images):
    # Đọc file dự đoán nhiều định dạng (JSONL, list JSON, dict) và ánh xạ về image_id
    by_name = {v["file_name"]: k for k, v in images.items()}
    text = Path(path).read_text(encoding="utf-8").strip()
    if Path(path).suffix == ".jsonl":
        items = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        items = json.loads(text)
    if isinstance(items, dict):
        items = [{"file_name": Path(p).name, "caption": r["captions"][0]["text"]} for p, r in items.items()]
    out, missing = {}, 0
    for it in items:
        cap = it.get("caption", it.get("generated_caption"))
        iid = it.get("image_id")
        if iid is None:
            iid = by_name.get(Path(it.get("file_name", "")).name)
        if iid in images and cap:
            out[iid] = cap
        else:
            missing += 1
    if missing:
        print(f"  {path}: bỏ qua {missing} dòng (không khớp ảnh nào hoặc caption rỗng)")
    return out


def to_rows(caps, images):
    # Chuyển dict {image_id: caption} thành danh sách bản ghi chuẩn cho file corpus
    return [{"image_id": i, "file_name": images[i]["file_name"], "caption": c} for i, c in caps.items()]


def cmd_import(a):
    # Nhập các file dự đoán vào captions/<model>.jsonl (gộp hoặc ghi đè corpus cũ)
    images = load_images(a.data_dir)
    out = corpus_path(a.model, a.captions_dir)
    old = {} if a.replace else {r["image_id"]: r for r in read_corpus(out)}
    caps = {i: r["caption"] for i, r in old.items()}
    for p in a.files:
        new = parse_predictions(p, images)
        print(f"  {p}: {len(new)} caption")
        caps.update(new)
    rows = to_rows(caps, images)
    for r in rows:
        prev = old.get(r["image_id"])
        if prev and prev.get("captions") and prev["caption"] == r["caption"]:
            r["captions"] = prev["captions"]
    write_corpus(out, rows)
    print(f"{len(caps)} ảnh -> {out}")


def cmd_human(a):
    # Tạo corpus tham chiếu human.jsonl từ caption người viết đầu tiên của mỗi ảnh
    images = load_images(a.data_dir)
    caps = {}
    for s in a.splits:
        caps.update({i: cs[0] for i, cs in load_refs(a.data_dir, s).items()})
    out = corpus_path(HUMAN, a.captions_dir)
    write_corpus(out, to_rows(caps, images))
    print(f"{len(caps)} ảnh (câu người viết đầu tiên) -> {out}")


def cmd_stats(a):
    # Thống kê số ảnh đã có caption theo từng split cho mọi model trong captions_dir
    images = load_images(a.data_dir)
    total = Counter(v["split"] for v in images.values())
    print("tổng ảnh:", dict(total))
    for p in sorted(Path(a.captions_dir).glob("*.jsonl")):
        rows = read_corpus(p)
        c = Counter(images[r["image_id"]]["split"] for r in rows if r["image_id"] in images)
        print(f"  {p.stem:<16} " + "  ".join(f"{s} {c[s]}/{total[s]}" for s in SPLITS))


def main():
    # Phân tích lệnh con CLI (import, human, stats) để quản lý các file caption corpus
    utf8_stdio()
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data_dir", default=DATA_DIR)
    common.add_argument("--captions_dir", default=CAPTIONS_DIR)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("import", parents=[common], help="nhập file dự đoán có sẵn vào captions/<model>.jsonl")
    p.add_argument("files", nargs="+")
    p.add_argument("--model", required=True, help="mã model, vd cnn_lstm / vit_trf / cnn_trf / qwen")
    p.add_argument("--replace", action="store_true", help="xoá corpus cũ của model thay vì gộp")
    p = sub.add_parser("human", parents=[common], help="baseline: câu người viết đầu tiên của mỗi ảnh")
    p.add_argument("--splits", nargs="+", default=list(SPLITS))
    sub.add_parser("stats", parents=[common], help="đếm ảnh đã có caption theo split")
    a = ap.parse_args()
    {"import": cmd_import, "human": cmd_human, "stats": cmd_stats}[a.cmd](a)


if __name__ == "__main__":
    main()
