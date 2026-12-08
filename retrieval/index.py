import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

from retrieval import utf8_stdio
import numpy as np

from retrieval.paths import DB
from retrieval.captions import CAPTIONS_DIR, DATA_DIR, corpus_path, load_images, read_corpus, row_captions
from retrieval.ports import get_text_encoder, provider_name
from retrieval.store import VectorStore
from retrieval.text_encoder import DEFAULT_TEXT_ENCODER


class Status:

    def __init__(self, status_dir, collection, **info):
        # Khởi tạo file theo dõi tiến độ index cho collection trong status_dir
        self.path = Path(status_dir) / f"{collection}.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.t0 = time.time()
        self.data = {"collection": collection, **info, "started_at": self.now()}

    @staticmethod
    def now():
        # Trả về mốc thời gian UTC hiện tại theo chuẩn ISO-8601
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    def write(self, **kw):
        # Cập nhật tốc độ/ETA và ghi file trạng thái theo kiểu atomic bằng os.replace
        self.data.update(kw, updated_at=self.now())
        done_now = self.data["done"] - self.data["skipped"]
        rate = done_now / max(time.time() - self.t0, 1e-6)
        left = self.data["total"] - self.data["done"]
        self.data.update(rate_per_s=round(rate, 1), eta_s=round(left / rate) if rate > 0 else None)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8")
        try:
            os.replace(tmp, self.path)
        except PermissionError:
            pass


def index_model(store, enc, model, captions_dir=CAPTIONS_DIR, data_dir=DATA_DIR, batch=256, recreate=False,
                status_dir=None):
    # Nhúng phần caption chưa có hoặc bị thay đổi của model vào Qdrant và cập nhật tiến độ
    path = corpus_path(model, captions_dir)
    rows = read_corpus(path)
    if not rows:
        raise SystemExit(f"Chưa có {path}: sinh bằng retrieval.caption_corpus hoặc nhập bằng retrieval.captions import")
    images = load_images(data_dir)
    rows = [{**images[r["image_id"]], "caption": r["caption"], "captions": row_captions(r)}
            for r in rows if r["image_id"] in images]
    multi = any(len(r["captions"]) > 1 for r in rows)
    name = store.ensure(model, enc.name, enc.dim, recreate, multi=multi)
    key = (lambda pl: tuple(pl.get("captions") or [])) if multi else (lambda pl: pl.get("caption"))
    have = {p.id: key(p.payload) for p in store.scroll(name, fields=("caption", "captions"))}
    todo = [r for r in rows if have.get(r["image_id"]) != (tuple(r["captions"]) if multi else r["caption"])]
    stale = len(set(have) - {r["image_id"] for r in rows})
    st = Status(status_dir or Path(DB) / "status", name, model=model, text_encoder=enc.name, dim=enc.dim, multi=multi)
    st.write(state="running", total=len(rows), done=len(rows) - len(todo), skipped=len(rows) - len(todo))
    try:
        with tqdm(total=len(rows), initial=len(rows) - len(todo), desc=name, unit="ảnh") as bar:
            for i in range(0, len(todo), batch):
                chunk = todo[i:i + batch]
                if multi:
                    V = enc.encode([c for r in chunk for c in r["captions"]])
                    vecs = np.split(V, np.cumsum([len(r["captions"]) for r in chunk])[:-1])
                else:
                    vecs = enc.encode([r["caption"] for r in chunk])
                store.upsert(name, chunk, vecs)
                bar.update(len(chunk))
                st.write(done=bar.n)
    except BaseException as e:
        st.write(state="interrupted" if isinstance(e, KeyboardInterrupt) else "failed", error=repr(e))
        raise
    st.write(state="done")
    print(f"{name}: {store.count(name)} vector ({len(todo)} mới nhúng, {len(rows) - len(todo)} giữ nguyên)"
          + (f" | {stale} điểm không còn trong corpus -> --recreate để dọn" if stale else ""))
    return name


def main():
    # Phân tích tham số CLI để nạp text encoder và đánh chỉ mục cho một hoặc nhiều model
    utf8_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", nargs="+", required=True, help="mã model, đọc captions/<model>.jsonl")
    ap.add_argument("--text_encoder", default=DEFAULT_TEXT_ENCODER)
    ap.add_argument("--db", default=DB, help="thư mục Qdrant local")
    ap.add_argument("--url", help="URL Qdrant server, vd http://localhost:6333 (bỏ qua --db)")
    ap.add_argument("--captions_dir", default=CAPTIONS_DIR)
    ap.add_argument("--data_dir", default=DATA_DIR)
    ap.add_argument("--batch", type=int, default=256, help="số caption mỗi lô nhúng + ghi DB")
    ap.add_argument("--recreate", action="store_true")
    a = ap.parse_args()

    t = time.time()
    enc = get_text_encoder(a.text_encoder)
    print(f"text encoder {enc.name} | {enc.dim} chiều | {getattr(enc, 'device', '?')} | provider {provider_name()}"
          f" | nạp {time.time() - t:.0f}s")
    store = VectorStore(a.db, a.url)
    try:
        for m in a.model:
            index_model(store, enc, m, a.captions_dir, a.data_dir, a.batch, a.recreate,
                        status_dir=Path(a.db) / "status")
    finally:
        store.close()


if __name__ == "__main__":
    main()
