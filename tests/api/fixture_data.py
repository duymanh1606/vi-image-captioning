"""Bộ dữ liệu giả 12 ảnh + vector DB tạm (encoder hash) -> test không cần data/, mạng hay GPU.
Dùng chung cho pytest (conftest.py) và test đầu-cuối của giao diện (web/tests/e2e):

    python -m tests.api.fixture_data serve --port 8765 --web web/dist

Trạng thái các cổng trong DB tạm:
    human          open           caption người viết cho cả 12 ảnh
    vit_trf        partial        chỉ 3 ảnh test, mỗi ảnh 2 caption (n-best -> collection multivector)
    cnn_trf        misconfigured  collection 8 chiều, encoder hash cho 512 chiều
    qwen           indexing       có 6 ảnh, file tiến độ đang "running"
    cnn_lstm       closed         chưa có collection
    qwen_zeroshot  closed
"""
import argparse
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from retrieval.index import index_model
from retrieval.ports import get_text_encoder
from retrieval.store import VectorStore

SPLITS = {"train": range(0, 6), "val": range(6, 9), "test": range(9, 12)}
SUBJECTS = ["con chó chạy trên bãi biển", "người đàn ông đi xe máy trên phố", "hai đứa trẻ chơi bóng trên sân cỏ",
            "con mèo nằm ngủ trên ghế", "chiếc thuyền trên dòng sông", "đĩa thức ăn trên bàn gỗ",
            "đàn bò gặm cỏ trên đồi", "người phụ nữ đang nấu ăn", "chiếc xe buýt màu vàng trên đường",
            "cô gái cầm ô dưới mưa", "con ngựa chạy trên cánh đồng", "ngôi nhà cao tầng bên đường"]


def refs(i):
    return [f"Một {SUBJECTS[i]}.", f"Có {SUBJECTS[i]} trong ảnh.", f"Bức ảnh chụp {SUBJECTS[i]}."]


# caption thứ 2 của vit_trf: không chung từ nào với caption đầu -> chỉ tìm ra được nhờ n-best
ALT = {9: "chiếc dù đen trong cơn giông", 10: "động vật bốn chân phi nước đại", 11: "toà chung cư kính phản chiếu"}


def write_jsonl(path, ids, caption, captions=None):
    with open(path, "w", encoding="utf-8") as f:
        for i in ids:
            row = {"image_id": i, "file_name": f"img_{i:03d}.jpg", "caption": caption(i)}
            if captions:
                row["captions"] = captions(i)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build(root):
    """Dựng data/, captions/, vector_db/ giả trong root (trạng thái cổng như docstring)."""
    root = Path(root)
    data = root / "data"
    (data / "images").mkdir(parents=True)
    for split, ids in SPLITS.items():
        images, anns = [], []
        for i in ids:
            Image.new("RGB", (448, 300), (20 * i, 100, 200 - 10 * i)).save(data / "images" / f"img_{i:03d}.jpg")
            images.append({"id": i, "file_name": f"img_{i:03d}.jpg", "source": "ktvic" if i % 2 else "uitviic"})
            anns += [{"id": 10 * i + j, "image_id": i, "caption": c} for j, c in enumerate(refs(i))]
        (data / f"captions_{split}.json").write_text(json.dumps({"images": images, "annotations": anns},
                                                                ensure_ascii=False), encoding="utf-8")

    caps = root / "captions"
    caps.mkdir()
    write_jsonl(caps / "human.jsonl", range(12), lambda i: refs(i)[0])
    write_jsonl(caps / "vit_trf.jsonl", SPLITS["test"], lambda i: f"{SUBJECTS[i]}", lambda i: [SUBJECTS[i], ALT[i]])
    write_jsonl(caps / "qwen.jsonl", range(6), lambda i: f"Ảnh {SUBJECTS[i]}.")

    db, status = root / "vector_db", root / "vector_db" / "status"
    store = VectorStore(db)
    enc = get_text_encoder("hash")
    for m in ("human", "vit_trf", "qwen"):
        index_model(store, enc, m, caps, data, status_dir=status)
    name = store.ensure("cnn_trf", "hash", 8)                   # sai số chiều có chủ đích
    v = np.ones((3, 8), np.float32) / np.sqrt(8)
    store.upsert(name, [{"image_id": i, "file_name": f"img_{i:03d}.jpg", "caption": "x"} for i in range(3)], v)
    store.close()

    st_path = status / "qwen__hash.json"
    st = json.loads(st_path.read_text(encoding="utf-8"))
    st.update(state="running", done=6, total=12, eta_s=5, updated_at=datetime.now(timezone.utc).isoformat())
    st_path.write_text(json.dumps(st), encoding="utf-8")
    return root


def serve(port, web_dir):
    import uvicorn

    from api.config import Settings
    from api.main import create_app

    root = Path(tempfile.mkdtemp(prefix="vic-e2e-"))
    build(root)
    s = Settings(db=str(root / "vector_db"), data_dir=str(root / "data"), thumb_dir=str(root / "thumbs"),
                 text_encoder="hash", reranker="hash", web_dir=web_dir, default_model="vit_trf")
    try:
        uvicorn.run(create_app(s), host="127.0.0.1", port=port, log_level="warning")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["serve"])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--web", default=os.environ.get("VIC_WEB_DIR", "web/dist"))
    a = ap.parse_args()
    serve(a.port, a.web)
