"""
finetune/download.py - Tải dataset cho hệ thống sinh mô tả ảnh (image captioning)

Các bộ được chọn (từ dễ -> khó):
  flickr8k  : ~8k ảnh, 5 caption EN/ảnh            -> dựng pipeline, baseline
  uitviic   : 3.850 ảnh COCO thể thao, 5 caption VI -> baseline tiếng Việt
  flickr30k : ~31k ảnh, 5 caption EN/ảnh            -> mở rộng dữ liệu
  coco      : ~123k ảnh, Karpathy split, 5 caption EN/ảnh -> pretrain (dịch sang VI sau)

KTVIC / UIT-OpenViIC chưa có link tải công khai -> xin tác giả, rồi giải nén vào data/ktvic, data/openviic.

Đầu ra thống nhất cho mọi bộ:
  data/<tên>/images/...
  data/<tên>/<split>.jsonl   mỗi dòng: {"image": "images/xxx.jpg", "captions": ["...", ...]}

Cài đặt:
  pip install -U datasets huggingface_hub pillow gdown requests tqdm

Ví dụ:
  python -m finetune.download                               # flickr8k + uitviic (nhẹ)
  python -m finetune.download --datasets flickr8k flickr30k
  python -m finetune.download --datasets coco               # ~19GB ảnh COCO 2014
"""

import argparse
import json
import os
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from tqdm import tqdm


# ----------------------------------------------------------------- tiện ích
def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  -> {path} ({len(rows)} ảnh)")


def download_file(url: str, dest: Path, chunk=1 << 20):
    """Tải 1 file, có hỗ trợ tải tiếp (resume) nếu bị ngắt."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    pos = tmp.stat().st_size if tmp.exists() else 0
    headers = {"Range": f"bytes={pos}-"} if pos else {}
    with requests.get(url, stream=True, headers=headers, timeout=60) as r:
        if r.status_code == 416:  # đã tải đủ
            tmp.rename(dest)
            return dest
        r.raise_for_status()
        if pos and r.status_code != 206:  # server không hỗ trợ resume
            pos = 0
        total = int(r.headers.get("content-length", 0)) + pos
        with open(tmp, "ab" if pos else "wb") as f, tqdm(
            total=total, initial=pos, unit="B", unit_scale=True, desc=dest.name
        ) as bar:
            for b in r.iter_content(chunk):
                f.write(b)
                bar.update(len(b))
    tmp.rename(dest)
    return dest


def download_many(pairs, workers=16):
    """Tải song song nhiều ảnh nhỏ: pairs = [(url, dest), ...]."""
    todo = [(u, d) for u, d in pairs if not d.exists()]
    if not todo:
        return

    def _one(u, d):
        d.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(u, timeout=30)
        r.raise_for_status()
        d.write_bytes(r.content)

    errors = 0
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(_one, u, d) for u, d in todo]
        for f in tqdm(as_completed(futs), total=len(futs), desc="ảnh"):
            if f.exception():
                errors += 1
    if errors:
        print(f"  ! {errors} ảnh tải lỗi, chạy lại lệnh để tải tiếp")


def save_hf_images(ds, img_dir: Path, name_fn):
    """Lưu cột 'image' (PIL) của HF dataset ra file .jpg."""
    img_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for i, ex in enumerate(tqdm(ds, desc=img_dir.parent.name)):
        fname = name_fn(ex, i)
        p = img_dir / fname
        if not p.exists():
            ex["image"].convert("RGB").save(p, quality=95)
        out.append((fname, ex))
    return out


def load_hf(repo, **kw):
    """load_dataset, nếu repo dùng loading script cũ thì đọc nhánh parquet tự chuyển."""
    from datasets import load_dataset

    try:
        return load_dataset(repo, **kw)
    except Exception as e:
        print(f"  load_dataset lỗi ({type(e).__name__}), thử nhánh refs/convert/parquet ...")
        return load_dataset(repo, revision="refs/convert/parquet", **kw)


# ----------------------------------------------------------------- các bộ dữ liệu
def get_flickr8k(root: Path, args):
    out = root / "flickr8k"
    ds = load_hf("jxie/flickr8k")
    for split in ds:
        rows = save_hf_images(ds[split], out / "images", lambda ex, i, s=split: f"{s}_{i:05d}.jpg")
        write_jsonl(
            out / f"{split}.jsonl",
            [{"image": f"images/{fn}", "captions": [ex[f"caption_{k}"] for k in range(5)]} for fn, ex in rows],
        )


def get_flickr30k(root: Path, args):
    out = root / "flickr30k"
    ds = load_hf("nlphuji/flickr30k", split="test")  # 1 split chứa tất cả, chia bằng cột 'split'
    rows = save_hf_images(ds, out / "images", lambda ex, i: ex["filename"])
    by_split = {}
    for fn, ex in rows:
        by_split.setdefault(ex["split"], []).append({"image": f"images/{fn}", "captions": list(ex["caption"])})
    for split, items in by_split.items():
        write_jsonl(out / f"{split}.jsonl", items)


COCO_ZIPS = {
    "train2014": "http://images.cocodataset.org/zips/train2014.zip",  # ~13GB
    "val2014": "http://images.cocodataset.org/zips/val2014.zip",      # ~6GB
}


def get_coco(root: Path, args):
    """Caption: Karpathy split (yerevann/coco-karpathy). Ảnh: zip chính thức COCO 2014."""
    out = root / "coco"
    ds = load_hf("yerevann/coco-karpathy")

    if args.coco_mode == "zip":
        for folder, url in COCO_ZIPS.items():
            if (out / "images" / folder).exists():
                continue
            z = download_file(url, out / "zips" / f"{folder}.zip")
            print(f"  giải nén {z.name} ...")
            with zipfile.ZipFile(z) as zf:
                zf.extractall(out / "images")
            if not args.keep_zips:
                z.unlink()
    else:  # tải từng ảnh theo URL, hợp khi chỉ cần 1 phần (dùng --limit)
        pairs = []
        for split in ds:
            sub = ds[split] if not args.limit else ds[split].select(range(min(args.limit, len(ds[split]))))
            pairs += [(ex["url"], out / "images" / ex["filepath"] / ex["filename"]) for ex in sub]
        download_many(pairs, args.workers)

    for split in ds:
        sub = ds[split] if not args.limit else ds[split].select(range(min(args.limit, len(ds[split]))))
        write_jsonl(
            out / f"{split}.jsonl",
            [{"image": f"images/{ex['filepath']}/{ex['filename']}", "captions": list(ex["sentences"])} for ex in sub],
        )


UITVIIC_GDRIVE_ID = "1YexKrE6o0UiJhFWpE8M5LKoe6-k3AiM4"  # link homepage trên card SEACrowd/uit_viic


def get_uitviic(root: Path, args):
    """Annotation từ Google Drive (định dạng giống COCO), ảnh tải theo coco_url."""
    import gdown

    out = root / "uitviic"
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    archive = raw / "uitviic_download"
    if not archive.exists():
        gdown.download(id=UITVIIC_GDRIVE_ID, output=str(archive), quiet=False)

    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(raw)
    else:
        shutil.copy(archive, raw / "annotations.json")

    json_files = [p for p in raw.rglob("*.json")]
    if not json_files:
        print("  ! Không tìm thấy file .json trong bản tải về, kiểm tra thư mục", raw)
        return

    for jf in json_files:
        data = json.loads(jf.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "images" not in data or "annotations" not in data:
            continue
        caps = {}
        for a in data["annotations"]:
            caps.setdefault(a["image_id"], []).append(a["caption"])

        pairs, rows = [], []
        for img in data["images"]:
            fname = img["file_name"]
            url = img.get("coco_url") or img.get("flickr_url")
            if url:
                pairs.append((url, out / "images" / fname))
            rows.append({"image": f"images/{fname}", "captions": caps.get(img["id"], [])})

        if not pairs:
            print(f"  ! {jf.name} không có coco_url -> chép ảnh COCO tương ứng vào {out/'images'} thủ công")
        download_many(pairs, args.workers)

        split = "train" if "train" in jf.stem.lower() else "test" if "test" in jf.stem.lower() else jf.stem
        write_jsonl(out / f"{split}.jsonl", rows)


DATASETS = {
    "flickr8k": get_flickr8k,
    "uitviic": get_uitviic,
    "flickr30k": get_flickr30k,
    "coco": get_coco,
}


def main():
    ap = argparse.ArgumentParser(description="Tải dataset image captioning")
    ap.add_argument("--datasets", nargs="+", default=["flickr8k", "uitviic"], choices=list(DATASETS))
    ap.add_argument("--out", default="data", help="thư mục lưu (mặc định: data/)")
    ap.add_argument("--coco-mode", choices=["zip", "url"], default="zip",
                    help="zip: tải zip chính thức (~19GB, nhanh); url: tải từng ảnh (dùng kèm --limit)")
    ap.add_argument("--limit", type=int, default=0, help="COCO: số ảnh tối đa mỗi split (0 = tất cả)")
    ap.add_argument("--workers", type=int, default=16, help="số luồng tải ảnh song song")
    ap.add_argument("--keep-zips", action="store_true", help="giữ lại file zip sau khi giải nén")
    args = ap.parse_args()

    if args.limit and args.coco_mode == "zip":
        args.coco_mode = "url"

    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        print(f"\n=== {name} ===")
        try:
            DATASETS[name](root, args)
        except Exception as e:
            print(f"  ! {name} lỗi: {e}")

    print("\nXong. KTVIC / UIT-OpenViIC: xin dữ liệu từ tác giả rồi đặt vào", root / "ktvic", "/", root / "openviic")


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
    main()