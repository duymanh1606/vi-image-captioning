"""Nạp vector DB đã dựng sẵn (storage/vector_db/vector_db.zip từ Kaggle / Colab) vào máy này, KHÔNG nhúng lại caption nào.

    python -m retrieval.restore                                             # zip mặc định -> storage/vector_db/qdrant (bản cũ đổi tên .bak-<giờ>)
    python -m retrieval.restore vector_db.zip --url http://localhost:6333   # chép vector vào Qdrant server (Docker)
    python -m retrieval.restore vector_db.zip --check                       # chỉ kiểm tra, không ghi gì
    python -m retrieval.restore path/to/vector_db_dir                       # nguồn là thư mục cũng được

Trước khi ghi, mọi collection trong nguồn phải qua kiểm tra (sai 1 cái là dừng, DB đích giữ nguyên):
    - tên collection đúng schema <model>__<encoder>, model có trong PORTS (retrieval/registry.py)
    - caption trong DB khớp đúng captions/<model>.jsonl (bỏ qua nếu máy này không có file đó, hoặc --no_captions)
    - image_id / file_name / split khớp storage/datasets/merged_clean, vector đã chuẩn hoá L2, số chiều thống nhất
Vì sao cần: nhúng lại 5 model x 8.174 caption bằng bge-m3 mất ~40 phút trên CPU, còn chép vector chỉ vài chục giây.

Đích local: giải nén cạnh thư mục đích rồi đổi tên (nguyên tử). API đang mở DB cũ thì bị từ chối thay vì làm hỏng DB.
Đích server: mỗi collection được upsert theo lô, xoá điểm thừa, ghi file tiến độ <status_dir>/<collection>.json giống
retrieval.index -> API đang chạy thấy "đang nạp x%" rồi tự mở cổng. Chạy lại bao nhiêu lần cũng được.
--fetch_encoder: tải luôn text encoder (và reranker nếu có --reranker, vd BAAI/bge-reranker-v2-m3) vào cache
HuggingFace (Docker: app chạy offline, cần model có sẵn).
"""
import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import time
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np

from retrieval import utf8_stdio
from retrieval.captions import CAPTIONS_DIR, DATA_DIR, corpus_path, load_images, read_corpus, row_captions
from retrieval.paths import DB, ZIP
from retrieval.registry import PORTS
from retrieval.reranker import DEFAULT_RERANKER
from retrieval.store import SEP, VectorStore, parse_collection

MARKER = "restored_from.json"        # trong thư mục DB local: nguồn đã nạp, để lần sau bỏ qua nếu không đổi
BATCH = 512


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def fingerprint(src):
    """Định danh nguồn: sha256 của zip, hoặc của meta.json + status/*.json nếu nguồn là thư mục."""
    src = Path(src)
    if src.is_file():
        return {"source": src.name, "sha256": sha256(src), "bytes": src.stat().st_size}
    h = hashlib.sha256()
    for p in sorted([src / "meta.json", *(src / "status").glob("*.json")]):
        if p.exists():
            h.update(p.name.encode() + p.read_bytes())
    return {"source": src.name, "sha256": h.hexdigest()}


def already_restored(src_fp, db):
    try:
        return json.loads((Path(db) / MARKER).read_text(encoding="utf-8"))["sha256"] == src_fp["sha256"]
    except (OSError, ValueError, KeyError):
        return False


def extract(zip_path, into):
    """Giải nén zip vào thư mục `into`. Zip có thể chứa thẳng meta.json hoặc 1 thư mục bọc ngoài (vd vector_db/)."""
    with zipfile.ZipFile(zip_path) as z:
        for n in z.namelist():
            if n.startswith("/") or ".." in Path(n).parts:
                raise SystemExit(f"{zip_path}: đường dẫn không an toàn trong zip: {n!r}")
        z.extractall(into)
    metas = sorted(Path(into).rglob("meta.json"), key=lambda p: len(p.parts))
    if not metas:
        raise SystemExit(f"{zip_path}: không có meta.json -> không phải thư mục Qdrant local")
    root = metas[0].parent
    (root / ".lock").unlink(missing_ok=True)       # khoá của máy đã dựng DB, không có ý nghĩa ở đây
    return root


# ---------------------------------------------------------------- kiểm tra
def check_source(store, data_dir=DATA_DIR, captions_dir=CAPTIONS_DIR, use_captions=True):
    """-> ([info mỗi collection], [lỗi]). Đọc toàn bộ điểm của nguồn (8.174 x 5, vài giây)."""
    images = load_images(data_dir) if data_dir and Path(data_dir).exists() else None
    if images is None:
        print(f"  (không có {data_dir}: bỏ qua kiểm tra image_id / file_name)")
    infos, errors = [], []
    names = [c.name for c in store.client.get_collections().collections]
    if not names:
        errors.append("nguồn không có collection nào")
    for name in sorted(names):
        if SEP not in name:
            errors.append(f"{name}: tên không đúng schema <model>{SEP}<encoder>")
            continue
        model, enc = parse_collection(name)
        if model not in PORTS:
            errors.append(f"{name}: model {model!r} không có trong PORTS (retrieval/registry.py)")
            continue
        multi = store.is_multi(name)
        recs = store.scroll(name, fields=("image_id", "file_name", "split", "caption", "captions"), with_vectors=True)
        dim = store.dim(name)
        info = {"collection": name, "model": model, "text_encoder": enc, "dim": dim, "count": len(recs),
                "multi": multi}
        infos.append(info)
        errs = []
        vecs = [v for p in recs for v in (p.vector if multi else [p.vector])]     # multivector: mọi vector của mọi ảnh
        V = np.asarray(vecs, np.float32).reshape(len(vecs), -1)
        if V.shape[1] != dim:
            errs.append(f"vector {V.shape[1]} chiều, collection khai báo {dim}")
        norm = np.linalg.norm(V, axis=1)
        if len(norm) and np.abs(norm - 1).max() > 1e-3:
            errs.append(f"vector chưa chuẩn hoá L2 (norm {norm.min():.3f}..{norm.max():.3f})")
        if images is not None:
            bad = [p.id for p in recs if p.id not in images or images[p.id]["file_name"] != p.payload.get("file_name")
                   or images[p.id]["split"] != p.payload.get("split")]
            if bad:
                errs.append(f"{len(bad)} điểm không khớp {data_dir} (vd image_id {bad[:3]})")
        cpath = corpus_path(model, captions_dir)
        if use_captions and cpath.exists():
            # multivector: so cả n-best; corpus đổi giữa 1 câu và n-best cũng tính là lệch
            got = (lambda pl: tuple(pl.get("captions") or [])) if multi else (lambda pl: (pl.get("caption"),))
            corpus = {r["image_id"]: tuple(row_captions(r)) for r in read_corpus(cpath)}
            diff = [p.id for p in recs if corpus.get(p.id) != got(p.payload)]
            missing = len(set(corpus) - {p.id for p in recs})
            if diff or missing:
                errs.append(f"lệch {cpath}: {len(diff)} caption khác, {missing} ảnh có trong file nhưng thiếu trong DB"
                            f" -> caption đã sinh lại sau khi dựng zip: chạy retrieval.index để nhúng lại")
            info["captions"] = f"lệch {len(diff) + missing}" if diff or missing else "khớp"
        else:
            info["captions"] = "không kiểm" if not use_captions else f"không có {cpath.name}"
        info["splits"] = {s: sum(p.payload.get("split") == s for p in recs) for s in ("train", "val", "test")}
        errors += [f"{name}: {e}" for e in errs]
        print(f"  {name:<28} {len(recs):>5} điểm  {dim} chiều  caption {info['captions']:<10} "
              + " ".join(f"{s} {n}" for s, n in info["splits"].items()) + ("  LỖI" if errs else "  ok"))
    return infos, errors


# ---------------------------------------------------------------- ghi
def restore_local(src_root, db, fp, keep_backup=True):
    """Đổi thư mục: src_root (đã kiểm tra) -> db. Bản cũ đổi tên db.bak-<giờ> (hoặc xoá nếu keep_backup=False)."""
    db = Path(db)
    if db.exists():
        try:                                       # thư mục đang bị API / index mở -> dừng, không đụng vào
            VectorStore(db).close()
        except RuntimeError as e:
            raise SystemExit(f"{db} đang bị process khác mở ({e}). Dừng API / retrieval.index rồi chạy lại.") from e
    (Path(src_root) / MARKER).write_text(json.dumps({**fp, "restored_at": datetime.now().isoformat(timespec="seconds")},
                                                    ensure_ascii=False, indent=1), encoding="utf-8")
    backup = None
    if db.exists():
        backup = db.with_name(f"{db.name}.bak-{datetime.now():%Y%m%d-%H%M%S}")
        db.rename(backup)
    shutil.move(str(src_root), str(db))
    if backup and not keep_backup:
        shutil.rmtree(backup)
        backup = None
    return backup


def restore_server(src_store, infos, url, status_dir, batch=BATCH):
    from qdrant_client import models

    from retrieval.index import Status
    dst = VectorStore(url=url)
    try:
        for info in infos:
            name, model = info["collection"], info["model"]
            dst.ensure(model, info["text_encoder"], info["dim"], multi=info.get("multi", False))
            st = Status(status_dir, name, model=model, text_encoder=info["text_encoder"], dim=info["dim"],
                        source="restore")
            st.write(state="running", total=info["count"], done=0, skipped=0)
            done, offset, keep = 0, None, set()
            t = time.time()
            try:
                while True:
                    pts, offset = src_store.client.scroll(name, limit=batch, offset=offset, with_payload=True,
                                                          with_vectors=True)
                    if pts:
                        dst.client.upsert(name, wait=True, points=[
                            models.PointStruct(id=p.id, vector=p.vector, payload=p.payload) for p in pts])
                        keep.update(p.id for p in pts)
                        done += len(pts)
                        st.write(done=done)
                    if offset is None:
                        break
                extra = [p.id for p in dst.scroll(name, fields=()) if p.id not in keep]
                if extra:
                    dst.client.delete(name, points_selector=models.PointIdsList(points=extra), wait=True)
            except BaseException as e:
                st.write(state="interrupted" if isinstance(e, KeyboardInterrupt) else "failed", error=repr(e))
                raise
            st.write(state="done")
            print(f"  {name:<28} {dst.count(name):>5} điểm trên server ({time.time() - t:.1f}s"
                  + (f", xoá {len(extra)} điểm thừa" if extra else "") + ")")
    finally:
        dst.close()


def fetch_encoder(name, kind="text encoder"):
    """Tải đúng các file sentence-transformers cần vào cache HF rồi nạp thử ở chế độ offline (kind: "text encoder"
    -> get_text_encoder, "reranker" -> get_reranker).
    Không nạp thẳng khi đang online: repo chỉ có pytorch_model.bin (vd bge-m3) thì transformers mở luồng nền tải thêm
    bản model.safetensors (~2,3 GB) và process đứng chờ luồng đó tới khi tải xong."""
    import os
    import subprocess

    from huggingface_hub import list_repo_files, snapshot_download
    t = time.time()
    files = list_repo_files(name)
    weights = "model.safetensors" if "model.safetensors" in files else "pytorch_model.bin"
    snapshot_download(name, allow_patterns=["*.json", "*.txt", "*.model", "1_Pooling/*", weights])
    if kind == "reranker":
        code = f"from retrieval.ports import get_reranker; print(get_reranker({name!r}).score('a', ['a']).shape[0])"
    else:
        code = f"from retrieval.ports import get_text_encoder; print(get_text_encoder({name!r}).dim)"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={**os.environ, "HF_HUB_OFFLINE": "1"})
    if r.returncode:
        raise SystemExit(f"nạp {name} offline không được:\n{r.stderr[-2000:]}")
    dim = f"{r.stdout.split()[-1]} chiều, " if kind != "reranker" else ""
    print(f"{kind} {name}: {dim}{weights}, nạp offline được ({time.time() - t:.0f}s)")


def main():
    utf8_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="?", default=ZIP, help="vector_db.zip hoặc thư mục Qdrant local")
    ap.add_argument("--db", default=DB, help="đích: thư mục Qdrant local")
    ap.add_argument("--url", help="đích: Qdrant server, vd http://localhost:6333 (bỏ qua --db)")
    ap.add_argument("--status_dir", help="file tiến độ cho API (mặc định <db>/status)")
    ap.add_argument("--data_dir", default=DATA_DIR)
    ap.add_argument("--captions_dir", default=CAPTIONS_DIR)
    ap.add_argument("--no_captions", action="store_true", help="không đối chiếu với captions/<model>.jsonl")
    ap.add_argument("--check", action="store_true", help="chỉ kiểm tra nguồn, không ghi")
    ap.add_argument("--force", action="store_true", help="nạp lại kể cả khi DB local đã nạp đúng nguồn này")
    ap.add_argument("--no_backup", action="store_true", help="xoá DB local cũ thay vì đổi tên .bak-<giờ>")
    ap.add_argument("--fetch_encoder", action="store_true",
                    help="tải sẵn text encoder của các collection + reranker vào cache HuggingFace")
    ap.add_argument("--reranker", default="none",
                    help=f"reranker tải kèm --fetch_encoder, vd {DEFAULT_RERANKER}; mặc định không tải")
    a = ap.parse_args()

    src = Path(a.source)
    if not src.exists():
        raise SystemExit(f"không thấy {src}")
    fp = fingerprint(src)
    if not a.url and not a.check and not a.force and already_restored(fp, a.db):
        print(f"{a.db} đã nạp từ {src.name} (sha256 {fp['sha256'][:12]}), bỏ qua. --force để nạp lại.")
        return

    # giải nén cạnh đích (cùng ổ đĩa -> đổi tên được), server thì vào thư mục tạm của hệ thống
    tmp_parent = Path(a.db).resolve().parent if not a.url else None
    with tempfile.TemporaryDirectory(prefix=".restore-", dir=tmp_parent) as tmp:
        if src.is_file():
            print(f"giải nén {src} ({fp['bytes'] / 2**20:.0f} MB, sha256 {fp['sha256'][:12]}) ...")
            root = extract(src, Path(tmp) / "db")
        else:
            root = Path(tmp) / "db"
            shutil.copytree(src, root, ignore=shutil.ignore_patterns(".lock"))
        print("kiểm tra nguồn:")
        store = VectorStore(root)
        try:
            infos, errors = check_source(store, a.data_dir, a.captions_dir, not a.no_captions)
            if errors:
                print("\nKHÔNG nạp, nguồn có lỗi:\n  " + "\n  ".join(errors), file=sys.stderr)
                raise SystemExit(1)
            if a.check:
                print("nguồn hợp lệ (--check: không ghi gì)")
                return
            if a.url:
                print(f"chép vector vào {a.url}:")
                restore_server(store, infos, a.url, a.status_dir or Path(a.db) / "status")
        finally:
            store.close()
        if not a.url:
            backup = restore_local(root, a.db, fp, keep_backup=not a.no_backup)
            print(f"-> {a.db}" + (f" (bản cũ: {backup})" if backup else ""))

    if a.fetch_encoder:
        for enc in sorted({i["text_encoder"] for i in infos} - {"hash"}):
            fetch_encoder(enc)
        if a.reranker.lower() not in ("none", "hash"):
            fetch_encoder(a.reranker, "reranker")
    print("xong. Kiểm tra: python -m retrieval.registry" + (f" --url {a.url}" if a.url else f" --db {a.db}"))


if __name__ == "__main__":
    main()
