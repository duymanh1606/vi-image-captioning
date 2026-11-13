"""Tiền xử lý UIT-ViIC (định dạng COCO) -> bản sạch, cùng định dạng COCO.

    python -m finetune.preprocess              # đọc mục `preprocess` trong config.yaml
    python -m finetune.preprocess --max_side 0 # CLI ghi đè config

Hoặc trong notebook:
    from finetune.preprocess import run_preprocess
    run_preprocess(**load_config(section="preprocess"))

Đầu ra:
    <out_dir>/<cùng tên file json gốc>   caption đã làm sạch
    <out_dir>/images/<file_name>         ảnh đã kiểm tra + thu nhỏ (max_side)
    <out_dir>/report.json                thống kê những gì đã sửa / loại
"""
import argparse
import json
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from .config import DEFAULT_CONFIG, load_config
from .text import accent_ratio, normalize_caption, syllables


def run_preprocess(data_dir, out_dir, image_dirs=(), max_side=448, min_syllables=4, max_syllables=40,
                   min_accent_ratio=0.2, no_download=False):
    """Làm sạch caption + ảnh, trả về dict report."""
    src, out = Path(data_dir), Path(out_dir)
    img_out = out / "images"
    img_out.mkdir(parents=True, exist_ok=True)
    image_dirs = [Path(d) for d in image_dirs] or [src / "images", src]

    files = sorted(p for p in src.glob("*.json") if "report" not in p.name)
    if not files:
        raise FileNotFoundError(f"Không thấy file .json nào trong {src}")
    splits = {p: json.load(open(p, encoding="utf-8")) for p in files}

    def split_rank(p):  # test > val > train khi xử lý rò rỉ
        n = p.name.lower()
        return 0 if "test" in n else 1 if "val" in n else 2

    report = {"files": {}, "leakage_removed": {}}
    seen_ids = {}
    for p in sorted(files, key=split_rank):
        ids = {im["id"] for im in splits[p]["images"]}
        leak = {i for i in ids if i in seen_ids}
        report["leakage_removed"][p.name] = len(leak)
        for i in ids - leak:
            seen_ids[i] = p.name
        splits[p]["_leak"] = leak

    def locate(info):
        for d in image_dirs:
            if (d / info["file_name"]).exists():
                return d / info["file_name"]
        if not no_download and info.get("coco_url"):
            tmp = img_out / ("_dl_" + info["file_name"])
            try:
                urllib.request.urlretrieve(info["coco_url"], tmp)
                return tmp
            except Exception:
                return None
        return None

    for p, data in splits.items():
        r = Counter()
        caps = defaultdict(list)
        for a in data["annotations"]:
            caps[a["image_id"]].append(a)

        images_ok, anns_ok = [], []
        for info in data["images"]:
            if info["id"] in data["_leak"]:
                r["image_leak"] += 1
                continue

            kept, seen = [], set()
            for a in caps.get(info["id"], []):
                raw = a["caption"]
                c = normalize_caption(raw)
                n = len(syllables(c))
                if c != raw:
                    r["caption_modified"] += 1
                if n < min_syllables:
                    r["caption_too_short"] += 1
                elif n > max_syllables:
                    r["caption_too_long"] += 1
                elif accent_ratio(c) < min_accent_ratio:
                    r["caption_no_accent"] += 1
                elif c.lower() in seen:
                    r["caption_duplicate"] += 1
                else:
                    seen.add(c.lower())
                    kept.append({**a, "caption": c})
            if not kept:  # lọc caption trước, để không lưu ảnh sẽ bị loại
                r["image_no_caption"] += 1
                continue

            path = locate(info)
            if path is None:
                r["image_missing"] += 1
                continue
            try:
                img = Image.open(path)
                img.load()
                img = img.convert("RGB")
            except Exception:
                r["image_corrupt"] += 1
                continue
            if max_side:
                img.thumbnail((max_side, max_side))
            img.save(img_out / info["file_name"], quality=95)
            if path.name.startswith("_dl_"):
                path.unlink()

            w, h = img.size
            images_ok.append({**info, "width": w, "height": h})
            anns_ok.extend(kept)

        r["images_in"], r["images_out"] = len(data["images"]), len(images_ok)
        r["captions_in"], r["captions_out"] = len(data["annotations"]), len(anns_ok)
        data.pop("_leak")
        data["images"], data["annotations"] = images_ok, anns_ok
        json.dump(data, open(out / p.name, "w", encoding="utf-8"), ensure_ascii=False)
        report["files"][p.name] = dict(r)
        print(p.name, dict(r), flush=True)

    json.dump(report, open(out / "report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("Xong ->", out)
    return report


def parse_args():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=str(DEFAULT_CONFIG))
    cfg = load_config(pre.parse_known_args()[0].config, section="preprocess")

    ap = argparse.ArgumentParser(parents=[pre])
    ap.add_argument("--data_dir", required="data_dir" not in cfg)
    ap.add_argument("--out_dir", required="out_dir" not in cfg)
    ap.add_argument("--image_dirs", nargs="*", default=[])
    ap.add_argument("--max_side", type=int, default=448, help="0 = giữ nguyên kích thước")
    ap.add_argument("--min_syllables", type=int, default=4)
    ap.add_argument("--max_syllables", type=int, default=40)
    ap.add_argument("--min_accent_ratio", type=float, default=0.2,
                    help="loại caption có quá ít âm tiết mang dấu (gõ không dấu)")
    ap.add_argument("--no_download", action="store_true", help="không tải ảnh thiếu từ coco_url")
    unknown = set(cfg) - {a.dest for a in ap._actions}
    if unknown:
        raise SystemExit(f"Khóa không hợp lệ trong config: {sorted(unknown)}")
    ap.set_defaults(**cfg)   # giá trị config làm mặc định, CLI ghi đè
    return ap.parse_args()


if __name__ == "__main__":
    args = vars(parse_args())
    args.pop("config")
    run_preprocess(**args)
