import pytest

from api.config import Settings
from retrieval import settings


def test_ui_config_endpoint(client):
    # Kiểm tra /api/config trả đúng thông số UI và giới hạn từ app.yaml
    body = client.get("/api/config").json()
    ui, lim = settings.section("ui"), settings.section("limits")
    assert body["search_k"] == ui["search_k"] and body["compare_k"] == ui["compare_k"]
    assert body["max_k"] == lim["max_k"] and body["query_max_len"] == lim["query_max_len"]
    assert body["examples"] == ui["examples"]


def test_search_k_default_comes_from_config(client):
    # Kiểm tra POST /api/search khi bỏ trống k sẽ dùng mặc định ui.search_k
    r = client.post("/api/search", json={"query": "chó", "model": "human"})
    assert r.status_code == 200 and r.json()["k"] == settings.section("ui")["search_k"]


def test_env_overrides_yaml():
    # Kiểm tra quy tắc biến môi trường VIC_* ghi đè YAML và giữ mặc định khi chuỗi rỗng
    api = settings.section("api")
    assert Settings.from_env({}).default_model == api["default_model"]
    assert Settings.from_env({"VIC_DEFAULT_MODEL": "qwen"}).default_model == "qwen"
    s = Settings.from_env({"VIC_DEFAULT_MODEL": "", "VIC_RERANKER": "", "VIC_HIDDEN_MODELS": ""})
    assert s.default_model == api["default_model"] and s.hidden_models == tuple(api["hidden_models"] or ())
    assert Settings.from_env({"VIC_RERANKER": "none"}).reranker is None
    assert Settings.from_env({"VIC_RERANKER": "BAAI/x"}).reranker == "BAAI/x"
    assert Settings.from_env({"VIC_HIDDEN_MODELS": "a, b"}).hidden_models == ("a", "b")


@pytest.fixture
def config_dir(tmp_path, monkeypatch):
    # Tạo thư mục config tạm qua VIC_CONFIG_DIR và xoá cache cấu hình trước/sau test
    monkeypatch.setenv("VIC_CONFIG_DIR", str(tmp_path))
    settings.load.cache_clear()
    yield tmp_path
    settings.load.cache_clear()


def test_ports_from_yaml(config_dir):
    # Kiểm tra đọc danh sách cổng và điền mặc định label, pipeline từ models.yaml
    (config_dir / "models.yaml").write_text("ports:\n  - {code: a, label: A}\n  - {code: b, pipeline: false}\n",
                                            encoding="utf-8")
    assert settings.ports() == [{"code": "a", "label": "A", "pipeline": True},
                                {"code": "b", "label": "b", "pipeline": False}]


def test_duplicate_port_rejected(config_dir):
    # Kiểm tra từ chối cấu hình khi có hai cổng trùng mã model trong models.yaml
    (config_dir / "models.yaml").write_text("ports:\n  - {code: a}\n  - {code: a}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="trùng"):
        settings.ports()


def test_missing_config_dir(config_dir):
    # Kiểm tra báo lỗi FileNotFoundError kèm gợi ý VIC_CONFIG_DIR khi thiếu file YAML
    with pytest.raises(FileNotFoundError, match="VIC_CONFIG_DIR"):
        settings.load("app")


def test_train_config(tmp_path):
    # Kiểm tra đọc file cấu hình train YAML, ghi đè bằng CLI và từ chối tham số sai
    pytest.importorskip("torch")
    from training.train import get_args
    a = get_args(["--config", "config/train/vit_s2.yaml"])
    assert a.unfreeze_last == 4 and a.lr == 1e-4 and a.init.endswith("vit_s1/best.pt")
    assert get_args(["--config", "config/train/vit_s2.yaml", "--epochs", "2"]).epochs == 2
    bad = tmp_path / "bad.yaml"
    bad.write_text("data_dir: x\nout_dir: y\nlearning_rate: 1\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        get_args(["--config", str(bad)])
    with pytest.raises(SystemExit):
        get_args(["--epochs", "1"])
