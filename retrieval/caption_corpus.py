"""[CẦN GPU - chạy trên Kaggle] Sinh caption cho toàn bộ ảnh bằng 1 mô hình -> captions/<model>.jsonl.

    python -m retrieval.caption_corpus --model vit_trf  --ckpt storage/models/checkpoints/vit_s2/best.pt
    python -m retrieval.caption_corpus --model cnn_trf  --ckpt storage/models/checkpoints/cnn_trf/best.pt
    python -m retrieval.caption_corpus --model cnn_lstm --ckpt storage/models/checkpoints/cnn_lstm/best.pt
    python -m retrieval.caption_corpus --model qwen --qwen Qwen/Qwen3.5-2B --lora storage/models/exports/qwen35_2b_lora --load_in_4bit

Nhiều caption mỗi ảnh (tăng recall: ảnh có nhiều cách tả, ảnh trùng caption top-1 vẫn tách được nhau):
    python -m retrieval.caption_corpus --model vit_trf --ckpt storage/models/checkpoints/vit_s2/best.pt --n_captions 5
    -> mỗi dòng thêm "captions" (n-best, câu đầu giữ nguyên caption cũ nếu đã có). Chạy được trên corpus 1 câu sẵn có:
       ảnh chưa đủ n câu được sinh lại và ghi nối thêm (dòng sau thắng). Sau đó index lại với --recreate.
    Qwen không có n-best -> vẫn 1 câu / ảnh.

Thứ tự test -> val -> train (xong test là chấm recall được); --splits test để chỉ làm test.
Ghi từng dòng ngay khi xong -> bị ngắt thì chạy lại đúng lệnh, ảnh đã có caption được bỏ qua.
Dùng đúng caption() của inference (beam 3, chế độ short, hậu xử lý) -> caption dùng để tìm = caption ứng dụng hiển thị.

Đây là "encoder ảnh của model M" trong cách caption-rồi-so-chữ, lấy qua cổng retrieval.ports.get_captioner():
có tầng model của A (model.registry) thì dùng của A (--ckpt/--qwen thành tham số ghi đè, có thể bỏ),
chưa có thì dùng adapter tạm chạy code sẵn có trong repo (cần --ckpt hoặc --qwen).
"""
import argparse
import json
import time
from pathlib import Path

from tqdm import tqdm

from retrieval import utf8_stdio
from retrieval.captions import CAPTIONS_DIR, DATA_DIR, SPLITS, corpus_path, load_images, read_corpus
from retrieval.ports import caption_many, get_captioner, provider_name


def main():
    utf8_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="mã model trong vector DB, vd vit_trf")
    ap.add_argument("--ckpt", help="checkpoint repo (cnn_lstm / vit_trf / cnn_trf)")
    ap.add_argument("--qwen", help="model Qwen gốc hoặc thư mục xuất (thay cho --ckpt)")
    ap.add_argument("--lora")
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--beam", type=int, default=3)
    ap.add_argument("--rep_penalty", type=float, default=1.2,
                    help="nên lấy theo best_decode_<model>.json (cấu hình chọn trên val) để khớp file chấm test")
    ap.add_argument("--mode", default="short", choices=["short", "detailed"])
    ap.add_argument("--n_captions", type=int, default=1, help="số caption khác nhau mỗi ảnh (n-best), mặc định 1")
    ap.add_argument("--splits", nargs="+", default=list(SPLITS))
    ap.add_argument("--limit", type=int, default=0, help="chỉ làm N ảnh đầu (chạy thử)")
    ap.add_argument("--data_dir", default=DATA_DIR)
    ap.add_argument("--captions_dir", default=CAPTIONS_DIR)
    a = ap.parse_args()
    out = corpus_path(a.model, a.captions_dir)
    old = {r["image_id"]: r for r in read_corpus(out)}
    n = max(1, a.n_captions)
    # đã chạy n-best (có trường "captions", kể cả khi beam chỉ ra ít hơn n câu khác nhau) thì xong
    done = {i for i, r in old.items() if n == 1 or "captions" in r}
    images = load_images(a.data_dir, a.splits)
    order = {s: i for i, s in enumerate(a.splits)}
    todo = sorted((v for k, v in images.items() if k not in done), key=lambda v: (order[v["split"]], v["image_id"]))
    todo = todo[:a.limit or None]
    print(f"{a.model}: {len(done)} ảnh đã có đủ {n} caption, còn {len(todo)} -> {out}")
    if not todo:
        return
    t = time.time()
    overrides = {k: v for k, v in dict(ckpt=a.ckpt, qwen=a.qwen, lora=a.lora, load_in_4bit=a.load_in_4bit,
                                       beam=a.beam, mode=a.mode, rep_penalty=a.rep_penalty).items() if v}
    captioner = get_captioner(a.model, **overrides)
    print(f"nạp mô hình {time.time() - t:.0f}s | provider {provider_name()}")
    out.parent.mkdir(parents=True, exist_ok=True)
    empty, failed = 0, []
    with open(out, "a", encoding="utf-8") as f:
        for im in tqdm(todo, unit="ảnh", mininterval=5):
            try:
                texts = caption_many(captioner, Path(a.data_dir) / "images" / im["file_name"], n)
            except OSError as e:                     # thiếu file / ảnh hỏng: bỏ qua, không dừng cả lượt chạy
                failed.append(im["file_name"])
                tqdm.write(f"lỗi {im['file_name']}: {e}")
                continue
            if not texts:
                empty += 1
                continue
            prev = old.get(im["image_id"])
            if prev:                                 # giữ câu hiển thị cũ làm câu đầu
                texts = [prev["caption"]] + [t for t in texts if t.lower() != prev["caption"].lower()]
            row = {"image_id": im["image_id"], "file_name": im["file_name"], "caption": texts[0]}
            if n > 1:
                row["captions"] = texts[:n]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    print(f"xong -> {out}" + (f" | {empty} ảnh không ra caption (bị lọc)" if empty else "")
          + (f" | {len(failed)} ảnh lỗi, chạy lại lệnh để thử lại" if failed else ""))


if __name__ == "__main__":
    main()
