import argparse
import io
import os
import threading
from pathlib import Path

from PIL import Image

from retrieval import settings

THUMB_SIZE = int(settings.section("thumbnails").get("size", 256))
THUMB_QUALITY = int(settings.section("thumbnails").get("quality", 80))


def thumb_path(thumb_dir, image_id) -> Path:
    # Trả về đường dẫn file thumbnail .webp ứng với image_id
    return Path(thumb_dir) / f"{image_id}.webp"


def make_thumbnail(src, size=THUMB_SIZE, quality=THUMB_QUALITY) -> bytes:
    # Đọc ảnh gốc, thu nhỏ theo cạnh dài tối đa size và mã hoá sang bytes WebP
    with Image.open(src) as im:
        im = im.convert("RGB")
        im.thumbnail((size, size), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "WEBP", quality=quality, method=4)
    return buf.getvalue()


def write_atomic(path: Path, data: bytes):
    # Ghi dữ liệu ra file tạm theo pid/thread rồi thay thế atomic bằng os.replace
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def build_all(images, image_dir, thumb_dir, size=THUMB_SIZE, quality=THUMB_QUALITY, force=False, progress=None):
    # Tạo trước toàn bộ thumbnail cho danh sách ảnh (bỏ qua ảnh đã có trừ khi force=True)
    made, skipped, failed = 0, 0, []
    for iid, im in images.items():
        out = thumb_path(thumb_dir, iid)
        if out.exists() and not force:
            skipped += 1
        else:
            try:
                write_atomic(out, make_thumbnail(Path(image_dir) / im["file_name"], size, quality))
                made += 1
            except OSError as e:
                failed.append((im["file_name"], repr(e)))
        if progress:
            progress()
    return made, skipped, failed


def main():
    # Chạy CLI tạo trước toàn bộ ảnh thu nhỏ .webp kèm thanh tiến độ
    from tqdm import tqdm

    from retrieval import utf8_stdio
    from retrieval.captions import DATA_DIR, load_images
    from retrieval.paths import THUMB_DIR
    utf8_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", default=DATA_DIR)
    ap.add_argument("--out", default=THUMB_DIR)
    ap.add_argument("--size", type=int, default=THUMB_SIZE)
    ap.add_argument("--quality", type=int, default=THUMB_QUALITY)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    images = load_images(a.data_dir)
    with tqdm(total=len(images), unit="ảnh") as bar:
        made, skipped, failed = build_all(images, Path(a.data_dir) / "images", a.out, a.size, a.quality, a.force,
                                          progress=bar.update)
    print(f"{made} tạo mới, {skipped} đã có -> {a.out}" + (f" | {len(failed)} lỗi: {failed[:3]}" if failed else ""))
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
