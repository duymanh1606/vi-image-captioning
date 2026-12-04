# Tầng API & điều phối + giao diện web: luồng truy vấn theo từng model (người C)

> Phạm vi: luồng **ONLINE**, từ câu tiếng Việt + model M tới danh sách ảnh kèm điểm, **cả backend lẫn frontend**.
> Backend: điểm cuối, kiểm tra tham số model, gọi xuống tầng truy hồi (B) và tầng model (A), phục vụ ảnh + ảnh thu nhỏ, ghi log,
> đóng gói Docker. Frontend: giao diện tìm kiếm trên từng model và màn **so sánh nhiều model** (tính năng chính).
> Cập nhật: 30/11/2026

---

## 1. Luồng truy vấn và vai trò từng tầng

```
Giao diện web (C) ──POST /api/search {query, model, k}──────────► API (C)
                  ──POST /api/search/compare {query, models, k}─►
  API (C)        kiểm tra tham số ─► cổng của M có tìm được không ─► Retriever.search(query, M, k)  (mỗi M một lần)
  Retriever (B)  ─► get_text_encoder(tên encoder ghi trong collection của M)   (A, qua retrieval.ports)
                 ─► Qdrant: collection <M>__<encoder>, cosine top-k
  API (C)        gắn URL ảnh + ảnh thu nhỏ, request_id, ghi log ─► JSON ─► giao diện hiển thị
```

Sơ đồ hai luồng của nhóm ứng với code hiện có như sau:

| Ô trong sơ đồ | Hiện thực trong repo | Ai làm |
| :-- | :-- | :-- |
| Encoder ảnh của model M (offline) | captioner M sinh 1 caption / ảnh (`retrieval.caption_corpus` hoặc `retrieval.captions import`), text encoder nhúng caption | A (model), B (chạy) |
| Vector DB, không gian riêng của M | collection Qdrant `<M>__<encoder>`, mỗi ảnh 1 vector | B |
| Câu tiếng Việt + model M | ô tìm kiếm + bộ chọn model trên giao diện web | **C** |
| Encoder văn bản của model M (online) | text encoder ghi trong tên collection của M (mặc định `BAAI/bge-m3`, 1024 chiều) | A (qua `retrieval.ports`) |
| Tìm láng giềng gần nhất | `Retriever.search()` → `VectorStore.search()`, cosine | B |
| Danh sách ảnh kèm điểm | JSON của API (rank, score, caption, URL ảnh) + lưới ảnh trên giao diện | **C** |

**Ràng buộc "cùng model, cùng số chiều".** B đã đảm bảo ở 2 chỗ: encoder của câu truy vấn được chọn theo tên collection, và
`search()` so số chiều encoder với collection. C thêm 2 lớp: tự kiểm tra lúc khởi động (mục 3.4), và **không bao giờ** cho
người dùng chọn encoder, chỉ cho chọn model.

**Nguyên tắc ranh giới.** Backend của C chỉ gọi `retrieval.search.Retriever`, `retrieval.registry` và
`retrieval.captions.load_images` / `load_refs` (tra thông tin ảnh). C không import code mô hình và không sửa `retrieval/`;
cần thêm gì thì đề nghị B (mục 12). Frontend chỉ nói chuyện với backend qua `/api/*`.

---

## 2. Hiện trạng (kiểm tra 30/11/2026)

| Phần | Tình trạng |
| :-- | :-- |
| `Retriever.search / ports / models` | **Có.** Đã chạy thử đầu-cuối bằng encoder `hash`: nhập caption, index, tìm, từ chối mã sai (`UnknownPortError`), từ chối cổng chưa mở (`PortClosedError`) |
| Vector DB thật | **Chưa có** `vector_db/`. Đã có dự đoán tập test (789 / 8.174 ảnh) của `cnn_lstm`, `cnn_trf`, `vit_s2`, `qwen35_2b`, `qwen35_2b_zeroshot` → mở được cổng `partial` ngay (bước 1) |
| Encoder `BAAI/bge-m3` | Chưa tải (~2,3 GB), chưa đo độ trễ |
| Kho ảnh | `data/merged_clean/images/`: 8.174 JPEG, cạnh dài 448 px, 577 MB. **Chưa có ảnh thu nhỏ** |
| Backend API, log, test | **Chưa có.** `fastapi`, `uvicorn`, `pytest` chưa cài |
| Frontend | **Chưa có.** Máy dev đã có Node 26.13 + npm 11.20 |
| Docker | Docker 29.9 + Compose v5.7 đã có; chưa có `Dockerfile` / `docker-compose.yml` |

---

## 3. Thiết kế API

### 3.1 Điểm cuối

| Method | Đường dẫn | Mục đích | Gọi xuống |
| :-- | :-- | :-- | :-- |
| GET | `/api/health` | còn sống không (Docker healthcheck) | — |
| GET | `/api/ready` | sẵn sàng phục vụ: kết nối được DB, encoder đã nạp, có ít nhất 1 cổng tìm được | `Retriever.ports()` |
| GET | `/api/models` | mọi cổng + trạng thái → bộ chọn model | `Retriever.ports()` + `registry.read_status()` |
| POST | `/api/search` | tìm ảnh bằng câu trên **1** model | `Retriever.search()` |
| POST | `/api/search/compare` | cùng một câu trên **nhiều** model, kết quả song song | `Retriever.search()` × N |
| GET | `/api/images/{image_id}` | ảnh gốc (448 px) | bảng image_id → file |
| GET | `/api/images/{image_id}/thumb` | ảnh thu nhỏ | thư mục ảnh thu nhỏ |
| GET | `/api/images/{image_id}/meta` | split, nguồn, các caption người viết (cho khung xem ảnh) | `load_images()` + `load_refs()` |
| GET | `/` và mọi đường dẫn không bắt đầu bằng `/api` | giao diện web (bản build của `web/`) | — |

- Tìm kiếm dùng POST + JSON body: tiếng Việt không phải mã hoá URL, dễ thêm trường sau này.
- Ảnh đi theo `image_id`, không theo `file_name`: không lộ đường dẫn trên đĩa, không có lỗi path traversal, đổi cách lưu ảnh
  không ảnh hưởng giao diện.
- Giao diện và API chung một origin, nên khi chạy thật **không cần CORS**. Khi dev, Vite proxy `/api` sang backend (mục 5.6).

### 3.2 Hợp đồng JSON: danh sách model và tìm trên 1 model

`GET /api/models`

```json
{
  "default_model": "vit_trf",
  "models": [
    {"code": "human", "label": "Caption người viết (tham chiếu)", "state": "open", "searchable": true,
     "count": 8174, "total": 8174, "coverage": 1.0, "text_encoder": "BAAI/bge-m3", "dim": 1024,
     "reference": true, "progress": null},
    {"code": "vit_trf", "label": "ViT (CLIP) + Transformer", "state": "partial", "searchable": true,
     "count": 789, "total": 8174, "coverage": 0.0965, "text_encoder": "BAAI/bge-m3", "dim": 1024,
     "reference": false, "progress": null},
    {"code": "qwen", "label": "Qwen3.5 + LoRA", "state": "indexing", "searchable": false,
     "count": 3100, "total": 8174, "coverage": 0.3793, "text_encoder": "BAAI/bge-m3", "dim": 1024,
     "reference": false, "progress": {"done": 3100, "total": 8174, "eta_s": 95}}
  ]
}
```

- Thứ tự `models` = thứ tự khai báo trong `PORTS` (`retrieval/registry.py`).
- `state`: `closed` / `indexing` / `partial` / `open` (của B), thêm `misconfigured` (của C, mục 3.4).
- `default_model` = `VIC_DEFAULT_MODEL` nếu cổng đó tìm được; không thì lấy cổng tìm được đầu tiên có `reference = false`.

`POST /api/search`

```json
{"query": "hai con chó chạy trên bãi biển", "model": "vit_trf", "k": 12, "split": null}
```

| Trường | Kiểu | Ràng buộc | Sai thì |
| :-- | :-- | :-- | :-- |
| `query` | string | sau khi bỏ khoảng trắng đầu cuối: 1–200 ký tự | 422 `VALIDATION_ERROR` |
| `model` | string | có trong `PORTS` | 400 `UNKNOWN_MODEL` |
| | | cổng đang `partial` hoặc `open` | 409 `MODEL_NOT_READY` |
| `k` | int | 1–50 (`MAX_K` trong `api/schemas.py`), mặc định 12 | 422 `VALIDATION_ERROR` |
| `split` | string \| null | `null` / `train` / `val` / `test` | 422 `VALIDATION_ERROR` |

```json
{
  "request_id": "9f2c4e0a1b7d4c55",
  "query": "hai con chó chạy trên bãi biển",
  "model": "vit_trf",
  "model_label": "ViT (CLIP) + Transformer",
  "text_encoder": "BAAI/bge-m3",
  "k": 12,
  "coverage": 1.0,
  "results": [
    {"rank": 1, "image_id": 2055, "score": 0.7671, "caption": "Con chó đang chạy trên bãi biển.",
     "split": "train", "source": "uitviic",
     "image_url": "/api/images/2055", "thumb_url": "/api/images/2055/thumb"}
  ],
  "latency_ms": {"encode": 41.2, "search": 3.1, "total": 47.9}
}
```

- `caption` là câu **model M** sinh cho ảnh đó. Giao diện hiện câu này dưới ảnh để người dùng hiểu vì sao ảnh khớp.
- `score` là cosine giữa câu truy vấn và caption, càng gần 1 càng giống. **Chỉ so được trong cùng một model.**
- `latency_ms.encode` và `latency_ms.search` lấy từ `Retriever`; `total` do API đo cho cả request.

`GET /api/images/{image_id}/meta`

```json
{"image_id": 2055, "split": "train", "source": "uitviic",
 "references": ["Con chó đang chạy trên bãi biển miệng ngậm bóng.", "..."]}
```

### 3.3 Hợp đồng JSON: so sánh nhiều model

`POST /api/search/compare`

```json
{"query": "hai con chó chạy trên bãi biển", "models": ["vit_trf", "cnn_trf", "cnn_lstm", "qwen"], "k": 8}
```

| Trường | Ràng buộc | Sai thì |
| :-- | :-- | :-- |
| `models` | 1–6 mã khác nhau; bỏ trống = mọi cổng tìm được, trừ cổng ẩn và cổng tham chiếu | mã lạ: 400 `UNKNOWN_MODEL` cho **cả** request |
| `k` | 1–20, mặc định 8 | 422 `VALIDATION_ERROR` |
| `query`, `split` | như `/api/search` | 422 `VALIDATION_ERROR` |

```json
{
  "request_id": "b71e0c2f9a3d4e10",
  "query": "hai con chó chạy trên bãi biển",
  "k": 8,
  "columns": [
    {"model": "vit_trf", "model_label": "ViT (CLIP) + Transformer", "coverage": 1.0,
     "results": [{"rank": 1, "image_id": 2055, "score": 0.7671, "caption": "...", "thumb_url": "...", "image_url": "..."}],
     "latency_ms": {"encode": 40.8, "search": 2.9}, "error": null},
    {"model": "qwen", "model_label": "Qwen3.5 + LoRA", "coverage": 0.3793, "results": [], "latency_ms": null,
     "error": {"code": "MODEL_NOT_READY", "message": "cổng 'qwen' đang nạp", "details": {"state": "indexing"}}}
  ],
  "latency_ms": {"total": 182.4}
}
```

- `columns` giữ đúng thứ tự `models` trong request.
- **Một model chưa sẵn sàng không làm hỏng cả màn so sánh.** Lỗi `MODEL_NOT_READY` nằm trong cột của model đó, các cột khác
  vẫn có kết quả. Chỉ lỗi tham số (mã lạ, `query` sai) mới làm hỏng cả request.
- Hiện mỗi model gọi `Retriever.search()` một lần, nên câu bị nhúng N lần (cùng encoder). Với bge-m3 trên CPU, khoảng
  40 ms × N. Nếu chậm, đề nghị B thêm `search_many` để chỉ nhúng một lần (mục 12).
- Ảnh nào xuất hiện ở nhiều cột do **frontend** tự tính từ `image_id`; API không trả thêm.

### 3.4 Kiểm tra tham số model (3 lớp)

1. **Mã có trong `PORTS`:** gọi `registry.check_port()`. Sai thì trả 400 `UNKNOWN_MODEL`, kèm danh sách mã hợp lệ trong
   `details`. Gõ nhầm (vd `vit-trf`) không bao giờ lặng lẽ thành một model khác.
2. **Cổng tìm được:** đọc trạng thái từ `ports()` (bộ nhớ đệm có TTL, mục 4.2). Nếu `closed`, `indexing` hoặc
   `misconfigured` thì trả 409 `MODEL_NOT_READY` (với compare: lỗi trong cột), kèm `state` và danh sách cổng đang tìm được.
3. **Cấu hình nhất quán (tự kiểm tra lúc khởi động):** với mỗi cổng tìm được, nạp encoder ghi trong collection rồi so số chiều
   với collection. Nếu lệch thì đánh dấu cổng `misconfigured`, loại khỏi danh sách tìm được và log `ERROR`. Như vậy lỗi cấu
   hình hiện ra ngay lúc khởi động, thay vì mỗi request ném `RuntimeError` thành lỗi 500.

### 3.5 Mã lỗi

Mọi lỗi dùng chung một dạng: `{"error": {"code", "message", "details"}, "request_id"}`.

| HTTP | `code` | Khi nào | Nguồn | Giao diện hiển thị |
| :-- | :-- | :-- | :-- | :-- |
| 422 | `VALIDATION_ERROR` | thiếu trường, `query` rỗng / quá dài, `k` ngoài khoảng, `split` sai | Pydantic | báo ngay dưới ô nhập |
| 400 | `UNKNOWN_MODEL` | mã model không có trong `PORTS` | `UnknownPortError` | tải lại danh sách model |
| 409 | `MODEL_NOT_READY` | cổng `closed` / `indexing` / `misconfigured` | `PortClosedError`, tự kiểm tra | "Model chưa sẵn sàng", gợi ý model khác |
| 404 | `IMAGE_NOT_FOUND` | `image_id` không có trong kho | bảng ảnh | ảnh giữ chỗ |
| 503 | `SEARCH_UNAVAILABLE` | không kết nối được Qdrant, encoder chưa nạp xong | lỗi kết nối của qdrant-client, lifespan | "Hệ thống đang khởi động", nút thử lại |
| 500 | `INTERNAL_ERROR` | lỗi khác; `request_id` dùng để tra log | — | thông báo chung + `request_id` |

`UnknownPortError` và `PortClosedError` đều kế thừa `ValueError`, nên phải bắt chúng **trước** `ValueError` chung.

---

## 4. Backend

### 4.1 Cấu trúc code

```
api/
  config.py        # Settings đọc biến môi trường VIC_* (mục 4.3)
  main.py          # create_app(): lifespan (tạo Retriever, nạp bảng ảnh, warm-up, tự kiểm tra), router, phục vụ web/dist
  service.py       # SearchService bọc Retriever: khoá (chế độ local), TTL cho ports(), tự kiểm tra, search, compare
  schemas.py       # Pydantic: SearchRequest/Response, CompareRequest/Response, ModelInfo, ImageMeta, ErrorBody
  errors.py        # đổi exception -> mã lỗi mục 3.5
  middleware.py    # request_id (header X-Request-ID) + 1 dòng log JSON / request
  routes/          # health.py, models.py, search.py, images.py, web.py (trả web/dist, SPA fallback về index.html)
  thumbnails.py    # python -m api.thumbnails: tạo ảnh thu nhỏ (chạy lại thì bỏ qua ảnh đã có)
  export_openapi.py# python -m api.export_openapi -> docs/openapi.json (frontend sinh kiểu từ file này)
  log_stats.py     # python -m api.log_stats logs/api.jsonl: p50/p95 theo model, tỷ lệ lỗi
tests/api/         # pytest + TestClient, DB tạm dựng bằng encoder hash
requirements-api.txt   # fastapi, uvicorn[standard], pytest
```

Chạy khi dev: `uvicorn api.main:app --reload --port 8000`, tài liệu tự sinh ở `http://localhost:8000/docs`.

### 4.2 Đồng thời và hiệu năng

- **Qdrant local** chỉ cho một process mở thư mục DB, và không được thiết kế cho truy cập đồng thời. Khi dev: chạy uvicorn
  **1 worker**, bọc lời gọi `Retriever` trong `threading.Lock` (FastAPI chạy endpoint đồng bộ trong threadpool). Không chạy
  `retrieval.index` trong lúc API đang mở DB local.
- **Qdrant server** (Docker): nhiều request đồng thời không vấn đề gì. Nhưng mỗi worker uvicorn sẽ nạp riêng một bản bge-m3
  (~2,3 GB RAM), nên vẫn giữ 1 worker.
- **Warm-up** trong lifespan: nạp encoder cho mọi cổng tìm được rồi chạy một truy vấn giả, để request đầu tiên không bị chậm.
  `/api/ready` chỉ trả 200 sau khi warm-up xong.
- **TTL cho `ports()`:** `Retriever` giữ kết quả `ports()` cho tới khi có `refresh=True`. `SearchService` tự refresh sau mỗi
  `VIC_PORTS_TTL_S` giây, để cổng vừa index xong hiện lên mà không cần khởi động lại API.

### 4.3 Cấu hình (biến môi trường)

| Biến | Mặc định | Ý nghĩa |
| :-- | :-- | :-- |
| `VIC_DB` | `vector_db` | thư mục Qdrant local (dev) |
| `VIC_QDRANT_URL` | trống | URL Qdrant server; có thì bỏ qua `VIC_DB` |
| `VIC_STATUS_DIR` | `vector_db/status` | file tiến độ `retrieval.index` ghi ra; phải dùng chung với tiến trình index |
| `VIC_DATA_DIR` | `data/merged_clean` | `captions_*.json` + `images/` |
| `VIC_THUMB_DIR` | `data/thumbs` | ảnh thu nhỏ |
| `VIC_WEB_DIR` | `web/dist` | bản build của giao diện; không có thì chỉ chạy API |
| `VIC_TEXT_ENCODER` | `BAAI/bge-m3` | `preferred_encoder` của `Retriever` |
| `VIC_DEFAULT_MODEL` | `vit_trf` | model chọn sẵn trên giao diện |
| `VIC_HIDDEN_MODELS` | trống | mã cổng ẩn khỏi `/api/models` (vd `human` khi demo) |
| `VIC_PORTS_TTL_S` | `30` | sau bao lâu đọc lại trạng thái cổng |
| `VIC_LOG_DIR` | `logs` | thư mục log |
| `VIC_LOG_QUERY` | `1` | `1`: ghi nguyên văn câu truy vấn; `0`: chỉ ghi độ dài + hash |

`Retriever` mặc định lấy thư mục status là `<db>/status`, kể cả khi dùng Qdrant server. Vì vậy API luôn truyền
`status_dir=VIC_STATUS_DIR` một cách tường minh.

---

## 5. Giao diện web

### 5.1 Công nghệ

| Phần | Chọn | Lý do |
| :-- | :-- | :-- |
| Khung | Vite + React + TypeScript | dev server nhanh, build ra file tĩnh để FastAPI phục vụ |
| Kiểu dữ liệu API | `openapi-typescript` + `openapi-fetch`, sinh từ `docs/openapi.json` | đổi schema ở backend thì frontend báo lỗi lúc build, không lệch hợp đồng |
| Gọi API | TanStack Query | cache `/api/models`, trạng thái đang tải / lỗi, bỏ kết quả của request cũ khi gõ câu mới |
| Định tuyến | React Router: `/` (tìm kiếm), `/compare` (so sánh) | trạng thái nằm trên URL, chia sẻ link và nút Back hoạt động đúng |
| Giao diện | Tailwind CSS | dựng lưới ảnh, cột so sánh nhanh, responsive dễ |
| Test | Vitest + Testing Library (thành phần), Playwright (đầu-cuối) | |

Phiên bản thư viện chốt lúc cài, commit `package-lock.json`.

### 5.2 Màn hình

**Tìm kiếm (`/?q=...&model=vit_trf`)**

```
┌──────────────────────────────────────────────────────────────────────────┐
│ Tìm ảnh bằng câu tiếng Việt                      [Tìm kiếm]  [So sánh]   │
├──────────────────────────────────────────────────────────────────────────┤
│ Model [ViT (CLIP) + Transformer       ▾]  [hai con chó chạy trên bãi… ][Tìm]
│ ⚠ Model này mới có 789 / 8.174 ảnh: kết quả chỉ nằm trong phần đó          │
├──────────────────────────────────────────────────────────────────────────┤
│ 12 kết quả · 48 ms (nhúng câu 41 · tìm 3)                                  │
│ ┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐         │
│ │  ảnh   │ │  ảnh   │ │  ảnh   │ │  ảnh   │ │  ảnh   │ │  ảnh   │         │
│ └────────┘ └────────┘ └────────┘ └────────┘ └────────┘ └────────┘         │
│ #1 ▮▮▮▮▯ 0.77                                                             │
│ "Con chó đang chạy trên bãi biển."   (câu model này sinh cho ảnh)          │
└──────────────────────────────────────────────────────────────────────────┘
```

- Chưa nhập gì: hiện vài câu mẫu bấm được (vd "hai con chó chạy trên bãi biển", "một người đàn ông đi xe máy trên phố").
- Đổi model thì tìm lại ngay với câu đang có. Gõ câu mới thì giữ nguyên model.
- Có `split` ở phần "Tuỳ chọn nâng cao" (mặc định: toàn bộ kho).

**So sánh (`/compare?q=...&models=vit_trf,cnn_trf,cnn_lstm,qwen`)**

```
┌──────────────────────────────────────────────────────────────────────────┐
│ [hai con chó chạy trên bãi biển                              ] [So sánh] │
│ [x] ViT+Trf  [x] CNN+Trf  [x] CNN+LSTM  [x] Qwen+LoRA  [ ] Qwen zero-shot  [ ] Tham chiếu │
├────────────────┬────────────────┬────────────────┬───────────────────────┤
│ ViT + Trf      │ CNN + Trf      │ CNN + LSTM     │ Qwen3.5 + LoRA        │
│ 789/8.174 · 52ms│ 789/8.174 · 47ms│ 789/8.174 · 45ms│ đang nạp 38%, ~2 phút │
│ [ảnh] 0.77 ●3  │ [ảnh] 0.71 ●2  │ [ảnh] 0.69     │                       │
│ [ảnh] 0.66     │ [ảnh] 0.64 ●3  │ [ảnh] 0.69     │                       │
│ ...            │ ...            │ ...            │                       │
└────────────────┴────────────────┴────────────────┴───────────────────────┘
●n = ảnh nằm trong top-k của n model. Rê chuột vào một ảnh thì ảnh đó sáng lên ở mọi cột có nó.
```

- Mặc định chọn mọi model tìm được, trừ cổng tham chiếu. Tối đa 6 cột; màn hẹp thì cuộn ngang.
- Mỗi cột có trạng thái riêng: đang tải, lỗi (lấy từ `error` của cột), hoặc kết quả.
- Điểm số chỉ so trong cột. Giao diện ghi rõ "không so điểm giữa các model".

**Khung xem ảnh (mở khi bấm vào ảnh, dùng chung cho cả hai màn)**
- Ảnh gốc 448 px, `image_id` · split · nguồn.
- Caption model sinh cho ảnh kèm `score`; trong màn so sánh: caption của **từng** model đã trả ảnh này.
- Các caption người viết (từ `/api/images/{id}/meta`) để đối chiếu.
- Phím ← → để sang ảnh trước / sau trong kết quả, Esc để đóng.

### 5.3 Bộ chọn model

- Lấy từ `/api/models`, hiện đúng thứ tự API trả về.
- `searchable = false`: hiện mờ, không chọn được, tooltip theo `state` ("chưa có dữ liệu", "đang nạp 38%, còn khoảng 2 phút",
  "lỗi cấu hình").
- `partial`: chọn được, kèm nhãn "789 / 8.174 ảnh".
- `reference = true` (`human`): nhãn "tham chiếu".
- Có model đang `indexing` thì gọi lại `/api/models` mỗi 30 giây để cập nhật tiến độ; không có thì không gọi lại.
- Model trên URL không còn tìm được (vd link cũ) thì chuyển về `default_model` và báo cho người dùng.

### 5.4 Trạng thái, lỗi, khả năng tiếp cận

- Mọi trạng thái màn hình đều suy ra từ URL. Tải lại trang hoặc gửi link cho người khác đều ra đúng kết quả.
- Đang tải: khung xương (skeleton) cho lưới ảnh. Lỗi: hiển thị theo bảng mục 3.5, kèm `request_id` khi là lỗi 500.
- Ảnh thu nhỏ tải lười (`loading="lazy"`), `alt` = caption model sinh.
- Dùng được hoàn toàn bằng bàn phím: Enter để tìm, Tab qua từng ảnh, Enter mở khung xem ảnh.
- Toàn bộ chữ trên giao diện bằng tiếng Việt.

### 5.5 Cấu trúc thư mục

```
web/
  index.html  package.json  package-lock.json  vite.config.ts  tsconfig.json
  src/
    api/schema.d.ts      # sinh từ docs/openapi.json (npm run gen:api), không sửa tay
    api/client.ts        # openapi-fetch + đổi lỗi API về một kiểu chung
    hooks/               # useModels, useSearch, useCompare (TanStack Query)
    components/          # ModelPicker, SearchBar, ResultGrid, ResultCard, ScoreBar, CompareColumn,
                         # ImageViewer, CoverageNotice, ErrorBanner, ExampleQueries
    pages/               # SearchPage, ComparePage
    App.tsx  main.tsx
  tests/                 # Vitest (thành phần), e2e/ (Playwright)
```

### 5.6 Chạy khi dev và build

```bash
uvicorn api.main:app --reload --port 8000     # cửa sổ 1: backend
cd web && npm run dev                          # cửa sổ 2: http://localhost:5173, proxy /api -> :8000
npm run gen:api                                # sau khi đổi schema backend: sinh lại kiểu từ docs/openapi.json
npm run build                                  # -> web/dist; backend phục vụ tại http://localhost:8000/
```

`gen:api` chạy `python -m api.export_openapi` rồi `openapi-typescript`. Sinh lại xong mà `git diff` có thay đổi nghĩa là
schema đã đổi, phải xem lại các chỗ frontend đang dùng.

---

## 6. Ảnh và ảnh thu nhỏ

- **Ảnh gốc** phục vụ thẳng từ `data/merged_clean/images/` (448 px, đủ để xem chi tiết). Bảng `image_id → (file_name, split,
  source)` và caption người viết dựng một lần lúc khởi động bằng `retrieval.captions.load_images()` / `load_refs()`.
- **Ảnh thu nhỏ:** `python -m api.thumbnails` tạo trước 8.174 file `data/thumbs/<image_id>.webp`, cạnh dài 256 px, WebP chất
  lượng 80 (ước tính 10–15 KB / ảnh, khoảng 100 MB). Chạy lại thì bỏ qua ảnh đã có. Tạo trước thay vì tạo lúc request vì kho ảnh
  cố định, không tốn CPU trong request.
- **Header cache:** `Cache-Control: public, max-age=31536000, immutable` + `ETag`, vì mỗi `image_id` không bao giờ đổi nội dung.
  Màn so sánh hay hiện cùng một ảnh ở nhiều cột, cache giúp ảnh chỉ tải một lần.
- Nếu thiếu file ảnh thu nhỏ: tạo ngay tại chỗ, lưu lại rồi trả về, và log `WARNING`.
- Ảnh người dùng tải lên (cho luồng sinh caption) **ngoài phạm vi** kế hoạch này. Khi làm thì lưu vào
  `uploads/<yyyy-mm-dd>/<uuid>.jpg` và tạo ảnh thu nhỏ theo cùng cơ chế.

---

## 7. Ghi log

Mỗi request ghi một dòng JSON, ra stdout và file `logs/api.jsonl` (xoay vòng theo ngày hoặc khi tới 10 MB):

```json
{"ts": "2026-12-02T03:15:20Z", "level": "INFO", "request_id": "9f2c4e0a1b7d4c55", "method": "POST",
 "path": "/api/search", "status": 200, "latency_ms": 47.9, "model": "vit_trf", "k": 12, "split": null,
 "query": "hai con chó chạy trên bãi biển", "query_len": 30, "n_results": 12, "top_score": 0.7671,
 "encode_ms": 41.2, "search_ms": 3.1, "error": null}
```

- Với `/api/search/compare`: một dòng cho request, có thêm `models` và mảng `per_model` (model, n_results, top_score,
  encode_ms, search_ms, error).
- `request_id`: lấy từ header `X-Request-ID` nếu có, không thì tự sinh. Trả lại trong cả header và body, kể cả khi lỗi.
- Không ghi log cho ảnh và file tĩnh (quá nhiều dòng, không có thông tin gì).
- Log lúc khởi động: cổng nào tìm được, encoder và số chiều của từng cổng, thời gian warm-up, cổng nào `misconfigured`.
- `python -m api.log_stats logs/api.jsonl` tính p50 / p95 theo model, tỷ lệ lỗi theo mã, các câu truy vấn hay gặp. Dùng để đo
  độ trễ thật và đưa vào báo cáo.

---

## 8. Docker

| Service | Image | Vai trò | Volume |
| :-- | :-- | :-- | :-- |
| `qdrant` | `qdrant/qdrant`, tag cùng minor với `qdrant-client` 1.20 (kiểm tra tag tồn tại trước khi chốt) | vector DB server | `qdrant_storage` (named volume) |
| `indexer` | build từ `Dockerfile`, profile `index`, chạy một lần | `retrieval.index --url http://qdrant:6333 ...` từ `captions/*.jsonl` | `./captions:ro`, `./data/merged_clean:ro`, `status`, `hf_cache` |
| `restore` | build từ `Dockerfile`, profile `restore`, chạy một lần | `retrieval.restore /app/vector_db.zip --url http://qdrant:6333 --fetch_encoder`: chép vector từ zip, không nhúng lại | `./vector_db.zip:ro`, `./captions:ro`, `./data/merged_clean:ro`, `status`, `hf_cache` |
| `app` | build từ `Dockerfile` | `uvicorn api.main:app`, 1 worker; phục vụ cả API lẫn giao diện | `./data/merged_clean:ro`, `./data/thumbs:ro`, `status:ro`, `hf_cache`, `./logs` |

- **`Dockerfile` nhiều giai đoạn:** giai đoạn 1 dùng image Node (bản LTS) để `npm ci && npm run build`; giai đoạn 2 dùng
  `python:3.12-slim` + torch bản **CPU** + `requirements-retrieval.txt` + `requirements-api.txt`, chép `web/dist` từ giai đoạn 1.
  Một container chạy cả API lẫn giao diện, không cần nginx.
- Image **không** cần checkpoint mô hình captioning, vì luồng truy vấn chỉ dùng text encoder.
- Thư mục DB local không gắn thẳng vào Qdrant server được (định dạng khác). Có `vector_db.zip` thì service `restore` đọc zip
  bằng `qdrant-client` (cùng version 1.20.0 với máy dựng zip), kiểm tra khớp `captions/` rồi chép vector sang server, mất
  khoảng 30 giây. Không có zip thì `indexer` nhúng lại từ `captions/*.jsonl`, khoảng 8 phút mỗi model trên CPU.
- bge-m3 được tải sẵn vào volume `hf_cache` một lần, rồi container chạy với `HF_HUB_OFFLINE=1`: không phải tải lại, chạy được
  khi không có mạng.
- `app` có healthcheck gọi `/api/health` và `depends_on: qdrant` (điều kiện healthy).
- Ước tính RAM: container `app` từ 4 GB trở lên (bge-m3 fp32 + torch). Qdrant giữ 6 cổng × 8.174 vector × 1024 chiều × 4 byte,
  khoảng 200 MB.

```bash
docker compose up -d qdrant
docker compose --profile restore run --rm restore     # có vector_db.zip; không có thì:
# docker compose --profile index run --rm indexer --model human cnn_lstm cnn_trf vit_trf qwen qwen_zeroshot
docker compose up -d app          # giao diện: http://localhost:8000   API: http://localhost:8000/docs
```

---

## 9. Tài liệu

Vai trò của C có hạng mục "tài liệu cho frontend". C tự làm frontend, nhưng tài liệu vẫn là sản phẩm bàn giao (cho báo cáo,
cho người tiếp quản):

- `docs/API.md`: luồng gọi, từng endpoint với lệnh `curl` + JSON mẫu (lấy đúng từ test hợp đồng), bảng mã lỗi, quy tắc bộ chọn
  model (mục 5.3).
- `docs/openapi.json`: xuất từ FastAPI, commit vào repo; cũng là nguồn sinh kiểu cho `web/`.
- README: thêm mục "Chạy ứng dụng tìm ảnh" (dev và Docker).

---

## 10. Kiểm thử

| Loại | Nội dung | Công cụ |
| :-- | :-- | :-- |
| Hợp đồng API | mọi endpoint trả đúng schema mục 3.2–3.3; mọi ví dụ trong `docs/API.md` chạy được | pytest + TestClient |
| Tham số model | **từng** cổng tìm được → 200; mã sai → 400; cổng `closed` / `indexing` → 409; `query` rỗng hoặc dài 201 ký tự, `k` = 0 hoặc 51, `split` sai → 422 | pytest, DB tạm dựng bằng encoder `hash` từ khoảng 50 ảnh |
| So sánh | 1 cổng chưa sẵn sàng → cột đó có `error`, các cột khác vẫn có kết quả; mã lạ → 400 cả request; giữ đúng thứ tự cột | pytest |
| Ràng buộc encoder | collection lệch số chiều → cổng `misconfigured`, `/api/search` trả 409 chứ không phải 500 | pytest (cố ý dựng collection sai chiều) |
| Ảnh | `image_id` có → 200, đúng content-type; không có → 404; id dạng `../x` → 404 hoặc 422 | pytest |
| Thành phần giao diện | bộ chọn model: mờ / nhãn đúng theo từng `state`; đếm ảnh trùng giữa các cột; hiển thị lỗi theo mã | Vitest + Testing Library |
| Đầu-cuối | mở trang → chọn model → tìm → thấy lưới ảnh; model chưa sẵn sàng không chọn được; màn so sánh hiện đủ cột; mở khung xem ảnh; link có `q` + `model` mở ra đúng kết quả | Playwright, backend dùng DB `hash` |
| Từng model thật | 20 câu truy vấn cố định × mọi cổng đang mở: 200, đủ `k` kết quả, top-1 hợp lý (xem bằng mắt) | script smoke |
| Độ trễ | 200 truy vấn tuần tự + 4 luồng đồng thời: p50 / p95 theo model, và cho compare với 4–6 model | script httpx; đối chiếu với `retrieval.evaluate` |
| Docker | `docker compose up` trên máy sạch → `/api/ready` trả 200, giao diện mở được, tìm được trên mọi cổng | checklist thủ công |

**Mục tiêu độ trễ (đề xuất, chốt sau khi đo ở bước 10):** `/api/search` p95 ≤ 300 ms, `/api/search/compare` với 4 model
p95 ≤ 600 ms, trên CPU với bge-m3; ảnh thu nhỏ ≤ 20 ms.

---

## 11. Các bước hoàn thành

Đánh dấu `[x]` khi xong. Cột "Xong khi" là tiêu chí nghiệm thu. Các bước đã xếp theo thứ tự nên làm.

| # | Việc | Xong khi |
| :-- | :-- | :-- |
| 0 | [ ] Chốt hợp đồng API (mục 3) với B; vẽ khung 2 màn hình (mục 5.2) | B đồng ý định dạng; khung màn hình đủ các trạng thái |
| 1 | [x] Dựng DB dev: mở các cổng `partial` từ dự đoán test có sẵn (encoder `hash` cho nhanh, lệnh ở dưới) | `python -m retrieval.registry`: `human` open, 5 cổng còn lại partial |
| 2 | [x] Khung backend: config, lifespan, `/health`, `/ready`, `/models`, `/search`, đổi lỗi theo mục 3.5, xuất `openapi.json` | `curl` tìm được trên từng cổng; mã sai → 400, cổng đóng → 409 |
| 3 | [x] Ảnh, ảnh thu nhỏ, `/meta` (mục 6) | 3 endpoint ảnh chạy được; đủ 8.174 ảnh thu nhỏ |
| 4 | [x] Khung frontend + màn **Tìm kiếm** (bộ chọn model, ô tìm, lưới ảnh, khung xem ảnh) | tìm được trên từng model qua giao diện, ở chế độ dev |
| 5 | [x] `/api/search/compare` + màn **So sánh** | so sánh 5 model trên một màn hình; cột lỗi không làm hỏng cột khác |
| 6 | [ ] `request_id` + log JSON (mục 7) | mỗi request đúng 1 dòng log đủ trường |
| 7 | [x] Test backend (pytest) | pytest chạy xanh, không cần mạng hay GPU |
| 8 | [x] Test frontend (Vitest) + đầu-cuối (Playwright) | các kịch bản mục 10 chạy xanh |
| 9 | [x] Backend phục vụ `web/dist`; hoàn thiện trạng thái tải / lỗi, bàn phím, màn hẹp | `npm run build` xong, mở `:8000` dùng được đầy đủ |
| 10 | [ ] Chuyển sang bge-m3: B index lại bằng encoder mặc định; thêm warm-up + tự kiểm tra; đo độ trễ | có bảng p50 / p95 theo model; chốt mục tiêu độ trễ |
| 11 | [x] Docker: `Dockerfile` nhiều giai đoạn + compose qdrant / indexer / app (mục 8) | chạy được từ máy sạch theo hướng dẫn |
| 12 | [ ] Tài liệu: `docs/API.md`, `docs/openapi.json`, mục README, `api/log_stats.py` (mục 9) | người khác chạy và hiểu được mà không cần hỏi lại |

**Mốc demo sớm:** xong bước 5 là đã demo được đầy đủ (tìm trên từng model + so sánh) với dữ liệu tập test.

**Tiến độ 30/11/2026:** xong bước 1–3.
- Backend: package `api/`, chạy `uvicorn api.main:app --port 8000`.
- Test: `pytest` chạy 31 test trên DB giả, phủ đủ 5 trạng thái cổng (open / partial / indexing / closed / misconfigured).
- Ảnh thu nhỏ: `python -m api.thumbnails` tạo 8.174 ảnh trong khoảng 1 phút, tổng 104 MB.
- Đặc tả: `docs/openapi.json`.
- Chạy với DB dev (encoder `hash`): `/api/search` mất khoảng 2 ms trên các cổng 789 ảnh, ảnh thu nhỏ khoảng 3 ms.
  Đây chưa phải số đo thật; độ trễ thật đo ở bước 10 với bge-m3.

**Tiến độ 04/12/2026:** xong bước 4, 5, 7, 8, 9 (mốc demo).
- `POST /api/search/compare`: cột lỗi (`MODEL_NOT_READY`) nằm trong `error` của cột, mã lạ → 400 cả request.
- Backend phục vụ `web/dist` (`VIC_WEB_DIR`, `api/web.py`): `/assets/*` cache 1 năm, mọi đường dẫn khác ngoài `/api` →
  `index.html`; `/api/*` sai vẫn là 404 JSON.
- `web/`: Vite + React 19 + TS 5 + Tailwind 4 + TanStack Query 5 + React Router 8, kiểu sinh từ `docs/openapi.json`.
  Ghim TypeScript 5: TypeScript 7 (bản Go) không có JS API mà `openapi-typescript` cần.
- Test: pytest 41, Vitest 15, Playwright 7 (backend thật trên DB giả `tests/api/fixture_data.py`).
- Đã thử với DB bge-m3 thật: 4 cổng `open` 8.174 ảnh + `qwen` `partial` 789 ảnh. `/api/search` khoảng 50–115 ms trên GPU,
  compare 4 model khoảng 360 ms (nhúng câu 4 lần). Chưa đo p50 / p95 có hệ thống (bước 10).
- Bước 11 (Docker): `Dockerfile` 2 giai đoạn (node:24-slim build giao diện → python:3.12-slim + torch 2.15 CPU), image
  2,16 GB; `docker-compose.yml` có `qdrant` (v1.20.3), `indexer` (profile `index`), `app`. Đã chạy thử theo đúng hướng dẫn
  README: indexer tải bge-m3 vào volume `hf_cache` rồi nhúng trên CPU ~18 caption/giây; `app` chạy offline, healthcheck
  healthy, `/api/search` ~180 ms trên CPU, ảnh thu nhỏ ~23 ms, trạng thái "đang nạp x%" hiện đúng khi chạy song song
  với indexer. Khác mục 8: `./data/thumbs` gắn đọc-ghi (ảnh thiếu tạo tại chỗ thì lưu lại); chưa gắn `./logs` vì bước 6
  chưa làm.
- Còn lại: bước 6 (log JSON), 10 (đo độ trễ), 12 (tài liệu `docs/API.md`, `api/log_stats.py`).

Lệnh cho bước 1 (chạy trên máy local, không cần GPU):

```bash
python -m retrieval.captions human
python -m retrieval.captions import checkpoints/cnn_lstm/test/pred_test_beam5.json           --model cnn_lstm
python -m retrieval.captions import checkpoints/cnn_trf/test/pred_test_beam3.json            --model cnn_trf
python -m retrieval.captions import checkpoints/vit_s2/test/pred_test_beam3.json             --model vit_trf
python -m retrieval.captions import checkpoints/qwen35_2b/test/pred_test_beam1.json          --model qwen
python -m retrieval.captions import checkpoints/qwen35_2b_zeroshot/test/pred_test_beam1.json --model qwen_zeroshot
python -m retrieval.index --model human cnn_lstm cnn_trf vit_trf qwen qwen_zeroshot --text_encoder hash
python -m retrieval.registry
```

Khi đã có collection bge-m3 chứa dữ liệu, `Retriever` tự ưu tiên chúng hơn collection `hash`
(`preferred_encoder`), nên backend và frontend không phải sửa gì.

---

## 12. Cần thống nhất với các tầng khác

| Với | Nội dung |
| :-- | :-- |
| B | Lịch mở cổng **đủ 8.174 ảnh** cho từng model bằng `retrieval.caption_corpus` (cần GPU; Qwen khoảng 1,4 s / ảnh theo lần chấm test, tức khoảng 3 giờ cho 7.385 ảnh còn lại) và index bằng `BAAI/bge-m3` |
| B | Thư mục status dùng chung giữa tiến trình index và API khi chạy Qdrant server (mục 4.3, mục 8) |
| B | *(đề nghị)* thêm `search_many(query, models, k)` để màn so sánh chỉ nhúng câu một lần; `ports()` trả thêm tiến độ khi đang index |
| B | Không đổi định dạng trả về của `Retriever.search()` / `ports()` mà không báo C; nếu đổi thì cập nhật test hợp đồng cùng lúc |
| A | Khi có `model.registry`: `python -m retrieval.ports --check --text_encoder BAAI/bge-m3` phải báo KHỚP CỔNG trước khi bàn giao. Đổi text encoder thì B phải index lại mọi cổng |
| Cả nhóm | Có hiện cổng `human` (tham chiếu) trên giao diện demo không; model mặc định là gì; danh sách câu mẫu trên màn hình chính |

---

## 13. Rủi ro

| Rủi ro | Ảnh hưởng | Cách xử lý |
| :-- | :-- | :-- |
| Qdrant local chỉ cho một process | API và tiến trình index tranh nhau thư mục DB | dev: dừng API trước khi index; Docker: dùng Qdrant server |
| bge-m3 nặng (~2,3 GB, trên CPU chậm hơn GPU) | tốn RAM container, độ trễ nhúng câu | 1 worker + warm-up; nếu p95 vượt mục tiêu thì thử `intfloat/multilingual-e5-base` (768 chiều), khi đó phải index lại mọi cổng |
| Màn so sánh nhúng câu N lần | độ trễ compare tăng theo số model | giới hạn 6 model; đề nghị B thêm `search_many` |
| Backend và frontend lệch hợp đồng | giao diện vỡ khi đổi schema | kiểu dữ liệu sinh từ `openapi.json`; build frontend báo lỗi ngay |
| Cổng chỉ phủ tập test (`partial`) | kết quả chỉ nằm trong 789 ảnh, khác hẳn khi có đủ kho | API trả `coverage`, giao diện hiện rõ |
| Nhiều ảnh có caption trùng nhau (hay gặp với CNN-LSTM) | nhiều ảnh cùng điểm, thứ tự trong nhóm hoà điểm là tuỳ ý | ghi chú trong `docs/API.md` và trên giao diện; không phải lỗi |
| `qdrant-client` và Qdrant server lệch version | lỗi khi gọi DB | ghim tag server cùng minor với client 1.20.0 |
| Encoder lúc index khác encoder lúc truy vấn | kết quả vô nghĩa | encoder lấy theo tên collection (B) + tự kiểm tra số chiều lúc khởi động (C) |
| Làm cả hai đầu, dễ dàn trải | trễ mốc demo | làm theo đúng thứ tự mục 11; giao diện chỉ 2 màn, không thêm tính năng ngoài kế hoạch trước mốc demo |

---

## 14. Định nghĩa hoàn thành

- Người dùng chọn được từng model trên giao diện. Model chưa sẵn sàng thì không chọn được và có lý do hiển thị.
- Với mỗi model đang mở, tìm kiếm trả tối đa `k` ảnh kèm điểm, caption, ảnh thu nhỏ, và p95 đạt mục tiêu đã chốt.
- Màn so sánh hiện tối đa 6 model cạnh nhau, đánh dấu ảnh trùng giữa các cột; một model lỗi không làm hỏng các cột khác.
- Mọi lỗi do tham số đầu vào trả mã lỗi rõ ràng; không có lỗi 500 nào do input.
- Mỗi request có `request_id` và đúng một dòng log; có bảng độ trễ theo model tính từ log.
- `docker compose up` trên máy sạch chạy được cả giao diện lẫn API theo tài liệu.
- `docs/API.md` + `docs/openapi.json` + mục README đủ để người khác chạy và hiểu mà không cần hỏi lại.
