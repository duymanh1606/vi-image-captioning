"""Bộ dữ liệu giả 12 ảnh + vector DB tạm (encoder hash) -> test không cần data/, mạng hay GPU.

Trạng thái các cổng trong DB tạm:
    human          open           caption người viết cho cả 12 ảnh
    vit_trf        partial        chỉ 3 ảnh test
    cnn_trf        misconfigured  collection 8 chiều, encoder hash cho 512 chiều
    qwen           indexing       có 6 ảnh, file tiến độ đang "running"
    cnn_lstm       closed         chưa có collection
    qwen_zeroshot  closed
"""
import json
from datetime import datetime, timezone

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.config import Settings
from api.main import create_app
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


def write_jsonl(path, ids, caption):
    with open(path, "w", encoding="utf-8") as f:
        for i in ids:
            f.write(json.dumps({"image_id": i, "file_name": f"img_{i:03d}.jpg", "caption": caption(i)},
                               ensure_ascii=False) + "\n")


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("vic")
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
    write_jsonl(caps / "vit_trf.jsonl", SPLITS["test"], lambda i: f"{SUBJECTS[i]}")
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


@pytest.fixture
def make_client(dataset, tmp_path):
    """Mỗi lần gọi dựng 1 app (lifespan chạy thật). Qdrant local chỉ cho 1 client mở DB -> mỗi test chỉ mở 1 app."""
    opened = []

    def make(**overrides):
        s = Settings(db=str(dataset / "vector_db"), data_dir=str(dataset / "data"), thumb_dir=str(tmp_path / "thumbs"),
                     text_encoder="hash", **overrides)
        c = TestClient(create_app(s))
        c.__enter__()
        opened.append(c)
        assert c.app.state.service.ready.wait(10), "warm-up không xong"
        return c

    yield make
    for c in opened:
        c.__exit__(None, None, None)


@pytest.fixture
def client(make_client):
    return make_client()
