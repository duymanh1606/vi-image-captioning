"""Hợp đồng API (docs/PLAN_C_api.md mục 3) trên DB tạm của conftest.py."""
import pytest

from api.thumbnails import build_all, thumb_path
from retrieval.captions import load_images
from retrieval.registry import PORTS


def err(r, status, code):
    assert r.status_code == status, r.text
    body = r.json()
    assert body["error"]["code"] == code, body
    assert body["request_id"] == r.headers["x-request-id"]
    return body["error"]


# ---------- hệ thống ----------
def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}
    assert r.headers["x-request-id"]


def test_ready(client):
    r = client.get("/api/ready")
    assert r.status_code == 200
    assert r.json() == {"ready": True, "searchable": ["human", "vit_trf"]}


def test_request_id_passthrough(client):
    assert client.get("/api/health", headers={"X-Request-ID": "abc-123"}).headers["x-request-id"] == "abc-123"
    for bad in ["has space", "x" * 65, "a;b"]:                     # sai định dạng -> tự sinh id mới
        rid = client.get("/api/health", headers={"X-Request-ID": bad}).headers["x-request-id"]
        assert rid != bad and len(rid) == 16


def test_unknown_route(client):
    err(client.get("/api/khong-co"), 404, "NOT_FOUND")


def test_internal_error_has_request_id(client, monkeypatch):
    def boom(*a, **k):
        raise KeyError("x")
    monkeypatch.setattr(client.app.state.service, "search", boom)
    e = err(client.post("/api/search", json={"query": "chó", "model": "human"}), 500, "INTERNAL_ERROR")
    assert "request_id" in e["message"]


# ---------- danh sách model ----------
def test_models_states(client):
    body = client.get("/api/models").json()
    by = {m["code"]: m for m in body["models"]}
    assert list(by) == list(PORTS)                                    # đúng thứ tự khai báo
    assert {c: m["state"] for c, m in by.items()} == {
        "human": "open", "cnn_lstm": "closed", "cnn_trf": "misconfigured", "vit_trf": "partial",
        "qwen": "indexing", "qwen_zeroshot": "closed"}
    assert [c for c, m in by.items() if m["searchable"]] == ["human", "vit_trf"]
    assert by["vit_trf"]["count"] == 3 and by["vit_trf"]["total"] == 12 and by["vit_trf"]["coverage"] == 0.25
    assert by["human"]["reference"] is True and by["vit_trf"]["reference"] is False
    assert by["qwen"]["progress"] == {"done": 6, "total": 12, "eta_s": 5}
    assert by["vit_trf"]["progress"] is None
    assert by["cnn_lstm"]["text_encoder"] is None and by["cnn_lstm"]["dim"] is None
    assert body["default_model"] == "vit_trf"


def test_default_model_fallback(make_client):
    c = make_client(default_model="cnn_lstm")                        # cổng mặc định chưa mở -> cổng thật đầu tiên
    assert c.get("/api/models").json()["default_model"] == "vit_trf"


def test_hidden_models(make_client):
    c = make_client(hidden_models=("human",))
    codes = [m["code"] for m in c.get("/api/models").json()["models"]]
    assert "human" not in codes
    e = err(c.post("/api/search", json={"query": "con chó", "model": "human"}), 400, "UNKNOWN_MODEL")
    assert "human" not in e["details"]["valid"]


# ---------- tìm kiếm ----------
@pytest.mark.parametrize("model,n_total", [("human", 12), ("vit_trf", 3)])
def test_search_each_searchable_model(client, model, n_total):
    r = client.post("/api/search", json={"query": "con chó chạy trên bãi biển", "model": model, "k": 5})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["request_id"] == r.headers["x-request-id"]
    assert body["model"] == model and body["text_encoder"] == "hash" and body["k"] == 5
    res = body["results"]
    assert len(res) == min(5, n_total)
    assert [x["rank"] for x in res] == list(range(1, len(res) + 1))
    assert all(a["score"] >= b["score"] for a, b in zip(res, res[1:]))
    for x in res:
        assert x["image_url"] == f"/api/images/{x['image_id']}"
        assert x["thumb_url"] == f"/api/images/{x['image_id']}/thumb"
        assert "file_name" not in x
    assert set(body["latency_ms"]) == {"encode", "search", "rerank", "total"}
    assert body["reranker"] == "hash"
    assert all(x["rerank_score"] is not None and x["score"] == x["rerank_score"] for x in res)


def test_multi_caption_finds_image_by_second_caption(client):
    # ALT[10] chỉ có trong caption thứ 2 của ảnh 10 (vit_trf có 2 caption / ảnh)
    body = client.post("/api/search", json={"query": "động vật bốn chân phi nước đại", "model": "vit_trf", "k": 1,
                                            "rerank": False}).json()
    top = body["results"][0]
    assert top["image_id"] == 10 and top["caption"] == "con ngựa chạy trên cánh đồng"
    assert body["reranker"] is None and top["rerank_score"] is None
    assert top["matched_caption"] == "động vật bốn chân phi nước đại"
    assert top["score"] == top["dense_score"] and body["latency_ms"]["rerank"] < 50


def test_rerank_reports_matched_caption(client):
    body = client.post("/api/search", json={"query": "động vật bốn chân phi nước đại", "model": "vit_trf",
                                            "k": 3}).json()
    top = body["results"][0]
    assert body["reranker"] == "hash" and top["image_id"] == 10
    assert top["matched_caption"] == "động vật bốn chân phi nước đại"
    assert [x["rerank_score"] for x in body["results"]] == sorted((x["rerank_score"] for x in body["results"]),
                                                                  reverse=True)


def test_rerank_off_on_server_cannot_be_enabled_by_request(make_client):
    c = make_client(reranker=None)
    body = c.post("/api/search", json={"query": "con chó", "model": "human", "k": 3, "rerank": True}).json()
    assert body["reranker"] is None and all(x["rerank_score"] is None for x in body["results"])


def test_search_finds_right_image(client):
    top = client.post("/api/search", json={"query": "con chó chạy trên bãi biển", "model": "human", "k": 1}).json()
    assert top["results"][0]["image_id"] == 0


def test_search_strips_query_and_filters_split(client):
    r = client.post("/api/search", json={"query": "  con mèo  ", "model": "human", "k": 12, "split": "val"}).json()
    assert r["query"] == "con mèo"
    assert {x["split"] for x in r["results"]} == {"val"} and len(r["results"]) == 3


def test_unknown_model(client):
    e = err(client.post("/api/search", json={"query": "con chó", "model": "vit-trf"}), 400, "UNKNOWN_MODEL")
    assert e["details"]["model"] == "vit-trf" and "vit_trf" in e["details"]["valid"]


@pytest.mark.parametrize("model,state", [("cnn_lstm", "closed"), ("qwen", "indexing"), ("cnn_trf", "misconfigured")])
def test_model_not_ready(client, model, state):
    e = err(client.post("/api/search", json={"query": "con chó", "model": model}), 409, "MODEL_NOT_READY")
    assert e["details"]["state"] == state
    assert e["details"]["searchable"] == ["human", "vit_trf"]


@pytest.mark.parametrize("payload", [
    {"query": "   ", "model": "human"},
    {"query": "a" * 201, "model": "human"},
    {"query": "con chó", "model": "human", "k": 0},
    {"query": "con chó", "model": "human", "k": 51},
    {"query": "con chó", "model": "human", "split": "abc"},
    {"query": "con chó"},
    {"query": "con chó", "model": "human", "encoder": "hash"},       # không cho chọn encoder
])
def test_validation(client, payload):
    e = err(client.post("/api/search", json=payload), 422, "VALIDATION_ERROR")
    assert e["details"] and all({"field", "message", "type"} <= set(d) for d in e["details"])


# ---------- so sánh ----------
def test_compare_keeps_order_and_isolates_not_ready_column(client):
    models = ["vit_trf", "qwen", "human", "cnn_lstm"]
    r = client.post("/api/search/compare", json={"query": "con chó chạy trên bãi biển", "models": models, "k": 4})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["request_id"] == r.headers["x-request-id"] and body["k"] == 4
    cols = body["columns"]
    assert [c["model"] for c in cols] == models
    by = {c["model"]: c for c in cols}
    for m, n in [("vit_trf", 3), ("human", 4)]:
        assert by[m]["error"] is None and len(by[m]["results"]) == n
        assert set(by[m]["latency_ms"]) == {"encode", "search", "rerank"}
        assert by[m]["results"][0]["thumb_url"].endswith("/thumb")
    for m, state in [("qwen", "indexing"), ("cnn_lstm", "closed")]:
        assert by[m]["results"] == [] and by[m]["latency_ms"] is None
        assert by[m]["error"]["code"] == "MODEL_NOT_READY" and by[m]["error"]["details"]["state"] == state
    assert by["vit_trf"]["coverage"] == 0.25 and by["human"]["coverage"] == 1.0
    assert by["human"]["results"][0]["image_id"] == 0


def test_compare_default_models_skip_reference(client):
    body = client.post("/api/search/compare", json={"query": "con chó"}).json()
    assert [c["model"] for c in body["columns"]] == ["vit_trf"] and body["k"] == 8


def test_compare_unknown_model_fails_whole_request(client):
    e = err(client.post("/api/search/compare", json={"query": "con chó", "models": ["human", "vit-trf"]}),
            400, "UNKNOWN_MODEL")
    assert e["details"]["model"] == "vit-trf"


@pytest.mark.parametrize("payload", [
    {"query": "", "models": ["human"]},
    {"query": "con chó", "models": ["human", "human"]},
    {"query": "con chó", "models": ["human"] + [f"m{i}" for i in range(6)]},
    {"query": "con chó", "models": ["human"], "k": 21},
    {"query": "con chó", "models": ["human"], "split": "abc"},
])
def test_compare_validation(client, payload):
    err(client.post("/api/search/compare", json=payload), 422, "VALIDATION_ERROR")


# ---------- giao diện (web/dist) ----------
def test_serves_web_build(make_client, tmp_path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><div id=root></div>", encoding="utf-8")
    (dist / "assets" / "app-abc.js").write_text("console.log(1)", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("x", encoding="utf-8")
    c = make_client(web_dir=str(dist))
    for path in ["/", "/compare", "/compare?q=ch%C3%B3&models=human"]:
        r = c.get(path)
        assert r.status_code == 200 and "id=root" in r.text and r.headers["cache-control"] == "no-cache"
    r = c.get("/assets/app-abc.js")
    assert r.status_code == 200 and "immutable" in r.headers["cache-control"]
    assert "id=root" in c.get("/..%2Fsecret.txt").text                  # không thoát khỏi dist
    err(c.get("/api/khong-co"), 404, "NOT_FOUND")                       # /api sai vẫn là lỗi JSON
    assert c.get("/api/models").status_code == 200


def test_no_web_build_means_api_only(client):
    err(client.get("/"), 404, "NOT_FOUND")


# ---------- ảnh ----------
def test_image(client):
    r = client.get("/api/images/3")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert "immutable" in r.headers["cache-control"]


def test_thumb_made_on_demand_then_served_from_disk(client):
    path = thumb_path(client.app.state.settings.thumb_dir, 4)
    assert not path.exists()
    r = client.get("/api/images/4/thumb")
    assert r.status_code == 200 and r.headers["content-type"] == "image/webp" and r.content[:4] == b"RIFF"
    assert path.read_bytes() == r.content
    r2 = client.get("/api/images/4/thumb")
    assert r2.status_code == 200 and r2.content == r.content


def test_meta(client):
    m = client.get("/api/images/9/meta").json()
    assert m["image_id"] == 9 and m["split"] == "test" and m["source"] == "ktvic"
    assert len(m["references"]) == 3 and m["references"][0].startswith("Một ")


@pytest.mark.parametrize("suffix", ["", "/thumb", "/meta"])
def test_image_not_found(client, suffix):
    err(client.get(f"/api/images/999{suffix}"), 404, "IMAGE_NOT_FOUND")
    err(client.get(f"/api/images/abc{suffix}"), 422, "VALIDATION_ERROR")
    assert client.get(f"/api/images/..%2F..%2Fsecret{suffix}").status_code in (404, 422)


def test_build_all_thumbnails(dataset, tmp_path):
    images = load_images(dataset / "data")
    made, skipped, failed = build_all(images, dataset / "data" / "images", tmp_path)
    assert (made, skipped, failed) == (12, 0, [])
    assert build_all(images, dataset / "data" / "images", tmp_path)[:2] == (0, 12)


# ---------- OpenAPI ----------
def test_openapi_lists_endpoints_and_errors(client):
    spec = client.get("/openapi.json").json()
    for p in ["/api/health", "/api/ready", "/api/models", "/api/search", "/api/search/compare", "/api/images/{image_id}",
              "/api/images/{image_id}/thumb", "/api/images/{image_id}/meta"]:
        assert p in spec["paths"], p
    assert {"400", "409", "422", "503"} <= set(spec["paths"]["/api/search"]["post"]["responses"])
