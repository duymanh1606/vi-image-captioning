import pytest
from fastapi.testclient import TestClient

from api.config import Settings
from api.main import create_app
from fixture_data import build


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    # Tạo kho dữ liệu và vector DB giả một lần dùng chung cho cả phiên chạy pytest
    return build(tmp_path_factory.mktemp("vic"))


@pytest.fixture
def make_client(dataset, tmp_path):
    # Fixture factory tạo TestClient FastAPI với tuỳ chọn ghi đè Settings và tự đóng sau test
    opened = []

    def make(**overrides):
        # Khởi tạo TestClient mới, chờ warm-up hoàn tất và đăng ký vào danh sách đóng cuối test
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
    # Trả về một TestClient mặc định cho các bài test API
    return make_client()
