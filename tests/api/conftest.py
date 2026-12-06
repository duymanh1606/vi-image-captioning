"""Bộ dữ liệu giả 12 ảnh + vector DB tạm (encoder hash) -> test không cần data/, mạng hay GPU.

Trạng thái các cổng trong DB tạm:
    human          open           caption người viết cho cả 12 ảnh
    vit_trf        partial        chỉ 3 ảnh test
    cnn_trf        misconfigured  collection 8 chiều, encoder hash cho 512 chiều
    qwen           indexing       có 6 ảnh, file tiến độ đang "running"
    cnn_lstm       closed         chưa có collection
    qwen_zeroshot  closed
"""
import pytest
from fastapi.testclient import TestClient

from api.config import Settings
from api.main import create_app
from fixture_data import build


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    return build(tmp_path_factory.mktemp("vic"))


@pytest.fixture
def make_client(dataset, tmp_path):
    """Mỗi lần gọi dựng 1 app (lifespan chạy thật). Qdrant local chỉ cho 1 client mở DB -> mỗi test chỉ mở 1 app."""
    opened = []

    def make(**overrides):
        kw = dict(db=str(dataset / "vector_db"), data_dir=str(dataset / "data"), thumb_dir=str(tmp_path / "thumbs"),
                  text_encoder="hash", reranker="hash", web_dir=str(tmp_path / "no-web"))
        s = Settings(**{**kw, **overrides})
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
