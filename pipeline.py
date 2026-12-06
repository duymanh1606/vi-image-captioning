"""Pipeline hoàn chỉnh của ứng dụng tìm ảnh: từ vector_db.zip (dựng trên Kaggle / Colab) tới giao diện chạy được.

    python -m pipeline                    # check -> restore -> eval -> thumbs -> web -> test, rồi in lệnh chạy app
    python -m pipeline --serve            # như trên, xong thì chạy app luôn (http://localhost:8000)
    python -m pipeline serve              # chỉ chạy app
    python -m pipeline restore eval       # chạy vài bước, theo thứ tự đã viết
    python -m pipeline docker             # bản Docker: build -> qdrant -> restore (chép vector, không nhúng lại) -> app
    python -m pipeline pack               # đóng gói storage/ phần cần để chạy app -> vic-runtime.tar (sang máy khác)
    python -m pipeline pack --full        # cả storage/ (dataset gốc, checkpoint, ...) -> vic-full.tar

Dữ liệu ngoài git nằm hết trong storage/ (cấu trúc: retrieval/paths.py). Sang máy mới: clone repo, giải nén tar ở gốc
repo (tar -xf vic-runtime.tar), rồi python -m pipeline.

Các bước (bước nào đã xong thì tự bỏ qua, chạy lại bao nhiêu lần cũng được):
    check    có đủ storage/datasets/merged_clean, captions/<model>.jsonl, storage/vector_db/vector_db.zip; đủ thư viện
    restore  python -m retrieval.restore vector_db.zip -> storage/vector_db/qdrant (kiểm tra caption khớp rồi mới thay DB)
    eval     python -m retrieval.evaluate trên test -> results/retrieval_local.{json,md}, đối chiếu recall với
             results/retrieval/retrieval_test.json đã commit (lệch > 0,5 điểm % thì báo)
    thumbs   python -m api.thumbnails -> storage/cache/thumbs/ (ảnh còn thiếu)
    web      npm ci (khi chưa có node_modules) + npm run build -> web/dist (khi mã nguồn mới hơn bản build)
    test     pytest (API) + npm test (giao diện)
    serve    uvicorn api.main:app
    pack     (chỉ khi gọi tên) tar storage/ để chép sang máy khác

Cần: Python đã cài requirements-infer/retrieval/api, Node 20+ (bước web, test). Docker chỉ cho bước docker.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

from retrieval import paths
from retrieval.registry import PIPELINE_MODELS

ROOT = Path(__file__).resolve().parent
PY = sys.executable
MODELS = PIPELINE_MODELS              # config/models.yaml: các cổng có pipeline: true
STAGES = ["check", "restore", "eval", "thumbs", "web", "test"]
EVAL_TOL = 0.005                       # lệch recall cho phép so với kết quả đã commit (0,5 điểm %)


def say(msg):
    print(f"\n\033[1m==> {msg}\033[0m", flush=True)


def run(cmd, cwd=ROOT, env=None):
    print("$ " + " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], cwd=cwd, env={**os.environ, **(env or {})})
    if r.returncode:
        raise SystemExit(f"lỗi ({r.returncode}): {' '.join(str(c) for c in cmd)}")


def npm():
    exe = shutil.which("npm")
    if not exe:
        raise SystemExit("không thấy npm: cài Node 20+ (bước web / test), hoặc bỏ bước đó: --skip web test")
    return exe


# ---------------------------------------------------------------- các bước
def check(a):
    say("check: dữ liệu, caption, vector DB, thư viện")
    problems = []
    data = ROOT / a.data_dir
    for f in ("captions_train.json", "captions_val.json", "captions_test.json", "images"):
        if not (data / f).exists():
            problems.append(f"thiếu {data / f} (chạy notebooks/02_prepare_data.ipynb)")
    n_img = sum(1 for _ in (data / "images").iterdir()) if (data / "images").exists() else 0
    print(f"  ảnh: {n_img} trong {data / 'images'}")
    for m in a.models:
        p = ROOT / "captions" / f"{m}.jsonl"
        n = sum(1 for line in p.read_text(encoding="utf-8").splitlines() if line.strip()) if p.exists() else 0
        print(f"  captions/{m}.jsonl: {n} dòng")
        if not n:
            problems.append(f"thiếu {p}")
    z = ROOT / a.zip
    if z.exists():
        print(f"  {a.zip}: {z.stat().st_size / 2**20:.0f} MB")
    elif not (ROOT / a.db / "meta.json").exists():
        problems.append(f"thiếu {z} và chưa có {a.db}/: tải zip về, "
                        "hoặc tự index: python -m retrieval.index --model ...")
    missing = []
    for mod in ("qdrant_client", "sentence_transformers", "fastapi", "uvicorn", "PIL", "pytest"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        problems.append(f"thiếu thư viện {missing}: pip install -r requirements-infer.txt "
                        f"-r requirements-retrieval.txt -r requirements-api.txt")
    else:
        ver = _pkg_version("qdrant-client")           # DB local lưu dạng pickle: phải đúng version đã dựng DB
        print(f"  qdrant-client {ver}")
        if ver and ver != "1.20.0":
            problems.append(f"qdrant-client {ver} != 1.20.0 (requirements-retrieval.txt): "
                            "DB local có thể không đọc được")
    if problems:
        raise SystemExit("check KHÔNG qua:\n  " + "\n  ".join(problems))
    print("  ok")


def _pkg_version(name):
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def restore(a):
    say(f"restore: {a.zip} -> {a.db}/")
    if not (ROOT / a.zip).exists():
        print(f"  không có {a.zip}, dùng {a.db}/ hiện có")
        return
    run([PY, "-m", "retrieval.restore", a.zip, "--db", a.db, "--data_dir", a.data_dir]
        + (["--force"] if a.force else []))
    run([PY, "-m", "retrieval.registry", "--db", a.db])


def evaluate(a):
    say("eval: Recall@K / MRR / độ trễ trên test, đối chiếu với kết quả đã commit")
    out = ROOT / "results" / "retrieval_local"
    run([PY, "-m", "retrieval.evaluate", "--models", *a.models, "--db", a.db, "--data_dir", a.data_dir,
         "--out", out.relative_to(ROOT)])
    ref_path = ROOT / "results" / "retrieval" / "retrieval_test.json"
    if not ref_path.exists():
        return
    ref = {r["model"]: r for r in json.loads(ref_path.read_text(encoding="utf-8"))}
    got = {r["model"]: r for r in json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))}
    keys = ["R@1", "R@5", "R@10", "MRR"]
    print(f"\n  so với {ref_path.relative_to(ROOT)} (điểm %, local - đã commit):")
    bad = []
    for m, r in got.items():
        if m not in ref:
            print(f"  {m:<10} (chưa có trong kết quả đã commit)")
            continue
        d = {k: r[k] - ref[m][k] for k in keys}
        print(f"  {m:<10} " + "  ".join(f"{k} {100 * r[k]:5.1f} ({100 * d[k]:+.1f})" for k in keys))
        if any(abs(v) > EVAL_TOL for v in d.values()):
            bad.append(m)
    if bad:
        print(f"  CẢNH BÁO: {bad} lệch > {100 * EVAL_TOL:.1f} điểm % -> zip / captions khác bản đã chấm")
    else:
        print("  khớp kết quả đã commit")


def thumbs(a):
    say("thumbs: ảnh thu nhỏ cho lưới kết quả")
    d = ROOT / a.thumb_dir
    n_img = sum(1 for _ in (ROOT / a.data_dir / "images").iterdir())
    n = sum(1 for _ in d.glob("*.webp")) if d.exists() else 0
    if n >= n_img:
        print(f"  đã có {n}/{n_img}, bỏ qua")
        return
    run([PY, "-m", "api.thumbnails", "--data_dir", a.data_dir, "--out", a.thumb_dir])


def _newest(paths):
    t = 0.0
    for p in paths:
        p = ROOT / p
        files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()] if p.exists() else []
        t = max([t] + [f.stat().st_mtime for f in files])
    return t


def web(a):
    say("web: build giao diện -> web/dist")
    w = ROOT / "web"
    installed = w / "node_modules" / ".package-lock.json"          # npm ghi lại sau mỗi lần cài
    if not installed.exists() or (w / "package-lock.json").stat().st_mtime > installed.stat().st_mtime:
        run([npm(), "ci", "--no-audit", "--no-fund"], cwd=w)
    src = ["web/src", "web/index.html", "web/public", "web/vite.config.ts", "web/tsconfig.json", "web/package.json"]
    dist = w / "dist" / "index.html"
    if dist.exists() and dist.stat().st_mtime >= _newest(src) and not a.force:
        print("  web/dist mới hơn mã nguồn, bỏ qua")
        return
    run([npm(), "run", "build"], cwd=w)


def test(a):
    say("test: API (pytest) + giao diện (vitest)")
    run([PY, "-m", "pytest", "-q"])
    if not (ROOT / "web" / "node_modules").exists():
        run([npm(), "ci", "--no-audit", "--no-fund"], cwd=ROOT / "web")
    run([npm(), "test"], cwd=ROOT / "web")


def serve(a):
    say(f"serve: http://localhost:{a.port}  (API: /docs, dừng: Ctrl+C)")
    run([PY, "-m", "uvicorn", "api.main:app", "--host", a.host, "--port", a.port],
        env={"VIC_DB": a.db, "VIC_DATA_DIR": a.data_dir, "VIC_THUMB_DIR": a.thumb_dir})


def wait_ready(url, timeout):
    t = time.time()
    last = ""
    while time.time() - t < timeout:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                return json.loads(r.read())
        except Exception as e:                       # noqa: BLE001 - chỉ chờ
            last = str(e)
            time.sleep(2)
    raise SystemExit(f"{url} chưa sẵn sàng sau {timeout}s ({last}): docker compose logs app")


def docker(a):
    say("docker: build image -> qdrant -> restore (chép vector từ zip) -> app")
    if not shutil.which("docker"):
        raise SystemExit("không thấy docker")
    # docker compose tự tạo thư mục rỗng cho đường dẫn bind mount không tồn tại (kể cả vector_db.zip) -> lỗi khó hiểu
    # trong container. Kiểm tra trên máy host trước.
    data = ROOT / paths.DATA_DIR                      # docker-compose.yml gắn đúng các đường dẫn mặc định này
    missing = [str(p.relative_to(ROOT)) for p in (data / "images", data / "captions_test.json") if not p.exists()]
    if missing:
        raise SystemExit(f"thiếu {missing}: giải nén merged_clean.zip (Drive vietcaption/) vào {paths.DATA_DIR}/")
    (ROOT / paths.THUMB_DIR).mkdir(parents=True, exist_ok=True)
    zip_path = ROOT / paths.ZIP
    if zip_path.is_dir():
        raise SystemExit(f"{paths.ZIP} là thư mục (docker tạo khi chạy compose lúc chưa có zip): xoá đi rồi chép zip vào")
    if not zip_path.exists():
        raise SystemExit(f"thiếu {paths.ZIP}: không có zip thì nhúng lại từ captions/ bằng "
                         f"`docker compose --profile index run --rm indexer`")
    dc = ["docker", "compose"]
    run(dc + ["build"])
    run(dc + ["up", "-d", "--wait", "qdrant"])
    run(dc + ["--profile", "restore", "run", "--rm", "restore"])
    run(dc + ["up", "-d", "app"], env={"VIC_PORT": str(a.port)})
    ready = wait_ready(f"http://localhost:{a.port}/api/ready", 600)
    print(f"  sẵn sàng: {ready}\n  giao diện http://localhost:{a.port} | dừng: docker compose down")


# pack: phần cần để chạy app (captions/ đã có trong git) / toàn bộ storage/ (trừ Qdrant local: sinh lại từ zip)
PACK_RUNTIME = [paths.DATA_DIR, paths.ZIP, paths.THUMB_DIR]
PACK_SKIP_FULL = [paths.DB]


def pack(a):
    kind = "full" if a.full else "runtime"
    out = ROOT / (a.out or f"vic-{kind}.tar")
    if a.full:
        items, skip = [str(paths.STORAGE)], {str((ROOT / s).resolve()) for s in PACK_SKIP_FULL}
    else:
        readmes = [str(p) for p in (paths.STORAGE / "README.md", paths.VECTOR / "README.md",
                                    paths.STORAGE / "cache" / "README.md") if (ROOT / p).exists()]
        items, skip = PACK_RUNTIME + readmes, set()
    say(f"pack: {kind} -> {out.name}")
    missing = [i for i in items if not (ROOT / i).exists()]
    if missing:
        raise SystemExit(f"thiếu {missing}")

    def keep(ti):                             # bỏ Qdrant local (+ bản .bak) khi --full: sinh lại từ vector_db.zip
        p = str((ROOT / ti.name).resolve())
        return None if any(p == s or p.startswith(s + os.sep) or p.startswith(s + ".bak-") for s in skip) else ti

    with tarfile.open(out, "w") as tar:       # không nén: ảnh jpg / webp / zip đã nén sẵn
        for i in items:
            print(f"  + {i}", flush=True)
            tar.add(i, filter=keep)
    print(f"  {out.stat().st_size / 2**30:.2f} GB -> {out}\n"
          f"  máy mới: clone repo, chép {out.name} vào gốc repo, tar -xf {out.name}, rồi python -m pipeline")


STEP = {"check": check, "restore": restore, "eval": evaluate, "thumbs": thumbs, "web": web, "test": test,
        "serve": serve, "docker": docker, "pack": pack}


def main():
    from retrieval import utf8_stdio
    utf8_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="*", metavar="bước", help=f"một hoặc nhiều trong {list(STEP)}; bỏ trống = {STAGES}")
    ap.add_argument("--skip", nargs="+", default=[], choices=list(STEP), help="bỏ các bước này")
    ap.add_argument("--serve", action="store_true", help="chạy xong thì chạy app luôn")
    ap.add_argument("--zip", default=paths.ZIP)
    ap.add_argument("--db", default=paths.DB)
    ap.add_argument("--data_dir", default=paths.DATA_DIR)
    ap.add_argument("--thumb_dir", default=paths.THUMB_DIR)
    ap.add_argument("--models", nargs="+", default=MODELS, help="model cần có caption + chấm điểm")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", default="8000")
    ap.add_argument("--force", action="store_true", help="restore lại zip, build lại web dù không đổi")
    ap.add_argument("--full", action="store_true", help="pack: cả storage/ thay vì chỉ phần chạy app")
    ap.add_argument("--out", help="pack: tên file tar (mặc định vic-runtime.tar / vic-full.tar)")
    a = ap.parse_args()
    os.chdir(ROOT)
    if bad := [s for s in a.stages if s not in STEP]:
        ap.error(f"bước không có: {bad}; chọn trong {list(STEP)}")

    stages = [s for s in (a.stages or STAGES) if s not in a.skip]
    if a.serve and "serve" not in stages:
        stages.append("serve")
    t = time.time()
    for s in stages:
        STEP[s](a)
    if not {"serve", "docker", "pack"} & set(stages):
        say(f"xong sau {time.time() - t:.0f}s. Chạy app: python -m pipeline serve  ->  http://localhost:{a.port}")


if __name__ == "__main__":
    main()
