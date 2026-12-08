import pytest

from api.thumbnails import build_all, thumb_path
from retrieval.captions import load_images
from retrieval.registry import PORTS


def err(r, status, code):
    # Kiểm tra response lỗi có đúng status, mã lỗi chuẩn và khớp x-request-id
    assert r.status_code == status, r.text
    body = r.json()
    assert body["error"]["code"] == code, body
    assert body["request_id"] == r.headers["x-request-id"]
    return body["error"]


def test_health(client):
    # Kiểm tra /api/health trả status ok và có header X-Request-ID
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}
    assert r.headers["x-request-id"]


def test_ready(client):
    # Kiểm tra /api/ready liệt kê đúng các cổng có thể tìm kiếm được
    r = client.get("/api/ready")
    assert r.status_code == 200
    assert r.json() == {"ready": True, "searchable": ["human", "vit_trf"]}


def test_request_id_passthrough(client):
    # Kiểm tra giữ nguyên X-Request-ID hợp lệ và cấp mới ID 16 ký tự nếu header sai định dạng
    assert client.get("/api/health", headers={"X-Request-ID": "abc-123"}).headers["x-request-id"] == "abc-123"
    for bad in ["has space", "x" * 65, "a;b"]:
        rid = client.get("/api/health", headers={"X-Request-ID": bad}).headers["x-request-id"]
        assert rid != bad and len(rid) == 16


def test_unknown_route(client):
    # Kiểm tra route /api không tồn tại trả lỗi 404 NOT_FOUND chuẩn ErrorBody
    err(client.get("/api/khong-co"), 404, "NOT_FOUND")


def test_internal_error_has_request_id(client, monkeypatch):
    # Kiểm tra ngoại lệ bất ngờ trả 500 INTERNAL_ERROR kèm thông báo có request_id
    def boom(*a, **k):
        # Hàm giả lập gây lỗi KeyError đột ngột khi tìm kiếm
        raise KeyError("x")
    monkeypatch.setattr(client.app.state.service, "search", boom)
    e = err(client.post("/api/search", json={"query": "chó", "model": "human"}), 500, "INTERNAL_ERROR")
    assert "request_id" in e["message"]


def test_models_states(client):
    # Kiểm tra GET /api/models phản ánh đủ 5 trạng thái cổng, độ phủ và tiến độ indexing
    body = client.get("/api/models").json()
    by = {m["code"]: m for m in body["models"]}
    assert list(by) == list(PORTS)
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
    # Kiểm tra fallback default_model sang cổng mở đầu tiên khi model mặc định đang đóng
    c = make_client(default_model="cnn_lstm")
    assert c.get("/api/models").json()["default_model"] == "vit_trf"


def test_hidden_models(make_client):
    # Kiểm tra hidden_models ẩn model khỏi /api/models và bị từ chối với 400 UNKNOWN_MODEL
    c = make_client(hidden_models=("human",))
    codes = [m["code"] for m in c.get("/api/models").json()["models"]]
    assert "human" not in codes
    e = err(c.post("/api/search", json={"query": "con chó", "model": "human"}), 400, "UNKNOWN_MODEL")
    assert "human" not in e["details"]["valid"]


@pytest.mark.parametrize("model,n_total", [("human", 12), ("vit_trf", 3)])
def test_search_each_searchable_model(client, model, n_total):
    # Kiểm tra tìm kiếm trên từng model mở trả đúng rank, thứ tự điểm, URL ảnh và latency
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
    # Kiểm tra tìm được ảnh qua caption thứ hai trong n-best và trả đúng matched_caption
    body = client.post("/api/search", json={"query": "động vật bốn chân phi nước đại", "model": "vit_trf", "k": 1,
                                            "rerank": False}).json()
    top = body["results"][0]
    assert top["image_id"] == 10 and top["caption"] == "con ngựa chạy trên cánh đồng"
    assert body["reranker"] is None and top["rerank_score"] is None
    assert top["matched_caption"] == "động vật bốn chân phi nước đại"
    assert top["score"] == top["dense_score"] and body["latency_ms"]["rerank"] < 50


def test_rerank_reports_matched_caption(client):
    # Kiểm tra khi bật rerank kết quả xếp đúng theo rerank_score giảm dần và giữ matched_caption
    body = client.post("/api/search", json={"query": "động vật bốn chân phi nước đại", "model": "vit_trf",
                                            "k": 3}).json()
    top = body["results"][0]
    assert body["reranker"] == "hash" and top["image_id"] == 10
    assert top["matched_caption"] == "động vật bốn chân phi nước đại"
    assert [x["rerank_score"] for x in body["results"]] == sorted((x["rerank_score"] for x in body["results"]),
                                                                  reverse=True)


def test_rerank_off_on_server_cannot_be_enabled_by_request(make_client):
    # Kiểm tra khi server tắt reranker thì request gửi rerank=True vẫn không chạy rerank
    c = make_client(reranker=None)
    body = c.post("/api/search", json={"query": "con chó", "model": "human", "k": 3, "rerank": True}).json()
    assert body["reranker"] is None and all(x["rerank_score"] is None for x in body["results"])


def test_search_finds_right_image(client):
    # Kiểm tra truy vấn khớp chính xác caption mẫu trả về đúng image_id=0 ở hạng 1
    top = client.post("/api/search", json={"query": "con chó chạy trên bãi biển", "model": "human", "k": 1}).json()
    assert top["results"][0]["image_id"] == 0


def test_search_strips_query_and_filters_split(client):
    # Kiểm tra cắt khoảng trắng hai đầu câu truy vấn và lọc kết quả theo split
    r = client.post("/api/search", json={"query": "  con mèo  ", "model": "human", "k": 12, "split": "val"}).json()
    assert r["query"] == "con mèo"
    assert {x["split"] for x in r["results"]} == {"val"} and len(r["results"]) == 3


def test_unknown_model(client):
    # Kiểm tra truyền mã model không tồn tại trả lỗi 400 UNKNOWN_MODEL
    e = err(client.post("/api/search", json={"query": "con chó", "model": "vit-trf"}), 400, "UNKNOWN_MODEL")
    assert e["details"]["model"] == "vit-trf" and "vit_trf" in e["details"]["valid"]


@pytest.mark.parametrize("model,state", [("cnn_lstm", "closed"), ("qwen", "indexing"), ("cnn_trf", "misconfigured")])
def test_model_not_ready(client, model, state):
    # Kiểm tra tìm trên model ở trạng thái closed/indexing/misconfigured trả 409 MODEL_NOT_READY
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
    {"query": "con chó", "model": "human", "encoder": "hash"},
])
def test_validation(client, payload):
    # Kiểm tra các đầu vào sai chuẩn của /api/search đều trả lỗi 422 VALIDATION_ERROR
    e = err(client.post("/api/search", json=payload), 422, "VALIDATION_ERROR")
    assert e["details"] and all({"field", "message", "type"} <= set(d) for d in e["details"])


def test_compare_keeps_order_and_isolates_not_ready_column(client):
    # Kiểm tra /api/search/compare giữ đúng thứ tự cột và cô lập lỗi 409 vào riêng cột chưa sẵn sàng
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
    # Kiểm tra khi compare không truyền models sẽ tự chọn mọi cổng mở trừ cổng tham chiếu human
    body = client.post("/api/search/compare", json={"query": "con chó"}).json()
    assert [c["model"] for c in body["columns"]] == ["vit_trf"] and body["k"] == 8


def test_compare_unknown_model_fails_whole_request(client):
    # Kiểm tra truyền mã model không tồn tại trong compare làm lỗi 400 toàn bộ request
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
    # Kiểm tra kiểm duyệt trùng model, quá số lượng cột hoặc quá giới hạn k của compare
    err(client.post("/api/search/compare", json=payload), 422, "VALIDATION_ERROR")


def test_serves_web_build(make_client, tmp_path):
    # Kiểm tra phục vụ web/dist, cache assets, fallback SPA, chặn path traversal và ưu tiên route /api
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
    assert "id=root" in c.get("/..%2Fsecret.txt").text
    err(c.get("/api/khong-co"), 404, "NOT_FOUND")
    assert c.get("/api/models").status_code == 200


def test_no_web_build_means_api_only(client):
    # Kiểm tra khi không có bản build frontend thì truy cập '/' trả 404 NOT_FOUND
    err(client.get("/"), 404, "NOT_FOUND")


def test_image(client):
    # Kiểm tra GET /api/images/{id} trả đúng ảnh JPEG với header Cache-Control immutable
    r = client.get("/api/images/3")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert "immutable" in r.headers["cache-control"]


def test_thumb_made_on_demand_then_served_from_disk(client):
    # Kiểm tra tạo thumbnail WebP ngay khi thiếu và phục vụ lại từ đĩa ở lần gọi sau
    path = thumb_path(client.app.state.settings.thumb_dir, 4)
    assert not path.exists()
    r = client.get("/api/images/4/thumb")
    assert r.status_code == 200 and r.headers["content-type"] == "image/webp" and r.content[:4] == b"RIFF"
    assert path.read_bytes() == r.content
    r2 = client.get("/api/images/4/thumb")
    assert r2.status_code == 200 and r2.content == r.content


def test_meta(client):
    # Kiểm tra GET /api/images/{id}/meta trả đúng split, source và các caption tham chiếu
    m = client.get("/api/images/9/meta").json()
    assert m["image_id"] == 9 and m["split"] == "test" and m["source"] == "ktvic"
    assert len(m["references"]) == 3 and m["references"][0].startswith("Một ")


@pytest.mark.parametrize("suffix", ["", "/thumb", "/meta"])
def test_image_not_found(client, suffix):
    # Kiểm tra mã ảnh không tồn tại (404), sai kiểu (422) hoặc path traversal trên các route ảnh
    err(client.get(f"/api/images/999{suffix}"), 404, "IMAGE_NOT_FOUND")
    err(client.get(f"/api/images/abc{suffix}"), 422, "VALIDATION_ERROR")
    assert client.get(f"/api/images/..%2F..%2Fsecret{suffix}").status_code in (404, 422)


def test_build_all_thumbnails(dataset, tmp_path):
    # Kiểm tra build_all tạo đủ 12 thumbnail mới ở lần 1 và bỏ qua hết ở lần chạy lại
    images = load_images(dataset / "data")
    made, skipped, failed = build_all(images, dataset / "data" / "images", tmp_path)
    assert (made, skipped, failed) == (12, 0, [])
    assert build_all(images, dataset / "data" / "images", tmp_path)[:2] == (0, 12)


def test_openapi_lists_endpoints_and_errors(client):
    # Kiểm tra /openapi.json liệt kê đủ các endpoint chính và mã lỗi của /api/search
    spec = client.get("/openapi.json").json()
    for p in ["/api/health", "/api/ready", "/api/models", "/api/search", "/api/search/compare", "/api/images/{image_id}",
              "/api/images/{image_id}/thumb", "/api/images/{image_id}/meta"]:
        assert p in spec["paths"], p
    assert {"400", "409", "422", "503"} <= set(spec["paths"]["/api/search"]["post"]["responses"])
