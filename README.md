# vi-image-captioning

Sinh mô tả ảnh tiếng Việt trên UIT-ViIC + KTVIC, và tìm ảnh bằng câu tiếng Việt dựa trên caption sinh ra. Nhóm so sánh 4 mô hình trên cùng dữ liệu và cùng cách chấm điểm (`evaluation.metrics`). 3 mô hình tự train dùng chung tokenizer và hàm `caption()`; Qwen3.5 dùng tokenizer riêng của nó.

| Mô hình | Cách train | Encoder | Decoder | Vai trò |
| :-- | :-- | :-- | :-- | :-- |
| CNN + LSTM | `--arch cnn_lstm` | ResNet-101 | LSTM + Bahdanau attention | baseline (B) |
| ViT + Transformer | `--arch vit_trf` | CLIP ViT-B/16 | Transformer decoder 4 lớp | mô hình chính (C) |
| CNN + Transformer | `--arch vit_trf --encoder resnet101` | ResNet-101 | Transformer decoder 4 lớp | đối chứng: chỉ khác decoder so với baseline |
| Qwen3.5-2B + LoRA | notebook 04 (Unsloth) | vision encoder của Qwen3.5 (đóng băng) | Qwen3.5 LM + LoRA r=16 | đối chứng: VLM có sẵn, chỉ fine-tune LoRA |

## Cấu trúc

```
notebooks/
  01_eda.ipynb              # local: khám phá dữ liệu
  02_prepare_data.ipynb     # chạy 1 lần: tải UIT-ViIC + KTVIC, gộp, tiền xử lý -> storage/datasets/merged_clean(.zip)
  03_train_colab.ipynb      # Colab: train 3 mô hình + grid giải mã trên val + chấm test, chỉ gọi script bên dưới
  04_finetune_colab.ipynb   # Colab: fine-tune LoRA cho Qwen3.5-2B, lưu adapter lên Drive (chấm điểm chạy local)
model/
  tokenizer.py              # Vocab dùng chung (tách âm tiết, <pad>=0 <bos>=1 <eos>=2 <unk>=3)
  encoders.py               # encoder ảnh pretrained (ResNet / CLIP) + transform ảnh
  embedding.py              # token + positional embedding cho Transformer decoder
  cnn_lstm.py               # CNNLSTMCaptioner
  vit_transformer.py        # ViTTransformerCaptioner
  factory.py                # build_captioner(arch) / load_captioner(ckpt): chọn mô hình theo tên
  convert_cnn_lstm.py       # chuyển checkpoint CNN + LSTM định dạng riêng của B sang định dạng chung
training/
  data.py                   # CocoCaptions (1 ảnh + ~5 caption), collate, vocab
  train.py                  # 1 script train / resume / eval cho 3 mô hình tự train
evaluation/
  metrics.py                # BLEU-1/4, CIDEr (theo âm tiết) + evaluate()
  compare.py                # gom metrics_*.json của các run thành bảng markdown
inference/
  caption.py                # CaptionModel.caption() -> JSON (interface T01), dùng cho mọi checkpoint repo
  postprocess.py            # chuẩn câu, lọc từ cấm, cờ tin cậy thấp
  qwen_caption.py           # QwenCaptioner: chạy / chấm Qwen3.5 (+ LoRA, 4-bit) trên máy local
config/                     # cấu hình YAML: app.yaml (API, giao diện, retrieval), models.yaml (danh sách model), train/*.yaml
retrieval/                  # tìm ảnh bằng câu tiếng Việt (mục 5)
  settings.py               # đọc config/*.yaml
  paths.py                  # đường dẫn mặc định trong storage/
  ports.py                  # 2 cổng mô hình: get_captioner(), get_text_encoder()
  registry.py               # cổng (mỗi mô hình 1 cổng, khai báo ở config/models.yaml) + trạng thái closed / indexing / partial / open
  captions.py               # corpus caption captions/<mã>.jsonl: nhập file dự đoán, baseline câu người viết
  caption_corpus.py         # [GPU] sinh caption cho toàn bộ ảnh bằng 1 mô hình
  text_encoder.py           # chuẩn hoá câu + text encoder (sentence-transformers / hash)
  reranker.py               # cross-encoder xếp lại top ứng viên lúc tìm (bge-reranker-v2-m3 / hash)
  store.py                  # vector DB Qdrant: mỗi (mô hình, text encoder) 1 collection
  index.py                  # nhúng theo lô vào DB, chạy tiếp được khi bị ngắt
  restore.py                # nạp storage/vector_db/vector_db.zip dựng sẵn vào DB local / Qdrant server, không nhúng lại
  search.py                 # Retriever.search(query, model, k) -> JSON cho API
  evaluate.py               # Recall@K, MRR, độ trễ trên tập test
api/                        # FastAPI: /api/models, /api/search, /api/search/compare, ảnh; phục vụ luôn web/dist (mục 6)
web/                        # giao diện Vite + React + TS: màn Tìm kiếm (/) và So sánh (/compare)
tests/                      # pytest cho api/ và retrieval.restore (DB giả, encoder hash; không cần mạng / GPU)
pipeline.py                 # 1 lệnh từ vector_db.zip tới app chạy được (mục 7)
docs/                       # kế hoạch từng thành viên
requirements-infer.txt      # máy local: dữ liệu, EDA, inference, Qwen
requirements-train.txt      # máy train (Colab / Kaggle)
requirements-retrieval.txt  # thêm cho retrieval/, cài sau requirements-infer.txt
```

Dữ liệu ngoài git gom hết vào **`storage/`** (đường dẫn mặc định khai báo một chỗ ở `retrieval/paths.py`; đặt ở chỗ khác thì `VIC_STORAGE=/đường/dẫn/storage`):

```
storage/
├── datasets/
│   ├── ktvic/, uitviic/          # bộ gốc: raw/ (annotation, zip tải về) + images/   (notebook 02)
│   └── merged_clean/             # [chạy app] images/ + captions_{train,val,test}.json
├── models/
│   ├── storage/models/checkpoints/<run>/        # best.pt, log, grid giải mã, test/ (+ best_decode_*.json, compare_*.md, vocab.json)
│   ├── storage/models/exports/qwen35_2b_lora/   # adapter LoRA của Qwen
│   └── sources/                  # checkpoint gốc nhận từ người khác (best_model_cnn_lstm.zip)
├── vector_db/
│   ├── vector_db.zip             # [chạy app] vector dựng sẵn trên Kaggle / Colab
│   ├── qdrant/                   # Qdrant local, giải nén từ zip (sinh lại được)
│   └── backups/
└── cache/thumbs/                 # ảnh thu nhỏ (sinh lại được)
```

**Chuyển sang máy khác:** ở máy cũ `python -m pipeline pack` (-> `vic-runtime.tar`, ~1,3 GB: đủ chạy app) hoặc
`python -m pipeline pack --full` (-> `vic-full.tar`: cả dataset gốc, checkpoint, adapter; bỏ `qdrant/` vì sinh lại từ zip).
Ở máy mới: clone repo, chép file tar vào gốc repo, `tar -xf vic-runtime.tar`, rồi `python -m pipeline`.

### Cấu hình (`config/`)

| File | Chứa | Ai đọc |
| :-- | :-- | :-- |
| `config/app.yaml` | thư mục storage; mặc định API (model mặc định, model ẩn, reranker...); giới hạn request (`max_k`, độ dài câu); giao diện (số ảnh mỗi lần tìm, câu mẫu); retrieval (text encoder, rerank_top); ảnh thu nhỏ | API, CLI `retrieval.*`, giao diện qua `GET /api/config` |
| `config/models.yaml` | danh sách cổng model: mã, tên hiển thị, có chạy trong `pipeline` không | mọi lệnh `retrieval.*`, API, `pipeline.py` |
| `config/train/*.yaml` | bộ tham số train: `cnn_lstm`, `vit_s1`, `vit_s2`, `cnn_trf` | `training.train --config` |

Ưu tiên: tham số dòng lệnh > biến môi trường `VIC_*` > YAML. Sửa YAML rồi khởi động lại API là có hiệu lực, giao diện
không phải build lại (Docker mount `config/` vào container: `docker compose restart app`). Đặt `config/` ở chỗ khác:
`VIC_CONFIG_DIR=/đường/dẫn/config`.

Không đưa lên git: `storage/`, mọi file `*.zip`, `vic-*.tar`, `results/` trừ `results/retrieval/`.
Có trên git: `captions/<model>.jsonl` (corpus caption để dựng lại vector DB) và `results/retrieval/` (bảng kết quả tìm ảnh).

Mọi lệnh chạy **từ thư mục gốc repo** dưới dạng `python -m <package>.<module>`.

## Pipeline

```
Huấn luyện
  02_prepare_data ──► storage/datasets/merged_clean/ ──► model.tokenizer ──► vocab.json (chung)
     ├─► training.train --arch cnn_lstm                      ┐
     ├─► training.train --arch vit_trf                       ├─► storage/models/checkpoints/<tên>/best.pt (chọn theo CIDEr val)
     ├─► training.train --arch vit_trf --encoder resnet101   ┘
     └─► 04_finetune_colab (Qwen3.5 + LoRA) ─────────────────► storage/models/exports/qwen35_2b_lora/

Chấm điểm (chọn tham số giải mã trên val, chấm test đúng 1 lần)
  training.train --eval_only           ┐
  inference.qwen_caption --split test  ┴─► storage/models/checkpoints/<tên>/test/metrics_test_beam*.json ──► evaluation.compare ──► bảng

Dùng trong ứng dụng
  inference.caption (CaptionModel) ──► JSON caption cho API
  retrieval: caption mọi ảnh ──► text encoder ──► Qdrant ──► Retriever.search() ──► JSON tìm ảnh cho API

Triển khai (python -m pipeline, mục 7)
  [Kaggle/Colab GPU] captions/*.jsonl ──► retrieval.index ──► vector_db/ ──► vector_db.zip
  [máy chạy app]     storage/vector_db/vector_db.zip ──► retrieval.restore (kiểm tra khớp captions/) ──► storage/vector_db/qdrant/ hoặc Qdrant server
                     ──► retrieval.evaluate (đối chiếu recall đã commit) ──► api + web ──► http://localhost:8000
```

### 1. Cài đặt và chuẩn bị dữ liệu (1 lần)

Cài torch bản CUDA theo pytorch.org trước, rồi:

```bash
pip install -r requirements-infer.txt                                 # dữ liệu, EDA, inference, Qwen
pip install -r requirements-infer.txt -r requirements-retrieval.txt   # thêm phần tìm ảnh (mục 5)
# chạy notebooks/02_prepare_data.ipynb -> storage/datasets/merged_clean/ và storage/datasets/merged_clean.zip
python -m model.tokenizer          # -> storage/datasets/merged_clean/vocab.json, cả nhóm dùng chung file này
```

Đưa `merged_clean.zip` và `vocab.json` lên `MyDrive/vietcaption/` để dùng trên Colab.

### 2. Huấn luyện

**3 mô hình tự train.** Trên Colab: mở `notebooks/03_train_colab.ipynb`, chạy phần 0 rồi phần của mô hình cần train (kết quả lưu vào `MyDrive/vietcaption/runs/`). Trên máy có GPU:

```bash
python -m training.train --config config/train/cnn_lstm.yaml
python -m training.train --config config/train/vit_s1.yaml
python -m training.train --config config/train/vit_s2.yaml     # mở 4 khối cuối ViT, khởi tạo từ vit_s1/best.pt
python -m training.train --config config/train/cnn_trf.yaml
```

Tham số trong `config/train/<run>.yaml` là mặc định; gõ thêm trên dòng lệnh để ghi đè (vd `--epochs 3 --out_dir /tmp/thu`).

- Chạy thử trước: thêm `--limit 64 --epochs 1 --out_dir /tmp/smoke`.
- Bị ngắt giữa chừng: chạy lại đúng lệnh, thêm `--resume storage/models/checkpoints/<tên>/last.pt`.
- Mỗi epoch chấm BLEU/CIDEr trên **val** (greedy), ghi `log.jsonl`; `best.pt` là checkpoint có CIDEr val cao nhất.
- Khi có `--init` / `--resume`, kiến trúc được đọc từ checkpoint, không cần `--arch`.

**Qwen3.5-2B + LoRA.** Mở `notebooks/04_finetune_colab.ipynb` trên Colab (T4), chạy thử với `SMOKE = True` trước rồi mới train thật. Notebook chỉ train và lưu adapter lên Drive (`vietcaption/runs/qwen35_2b/lora/`). Tải thư mục đó về `storage/models/exports/qwen35_2b_lora/`. Prompt và kích thước ảnh lúc train được lưu trong `qwen_config.json` cạnh adapter, inference local đọc lại để dùng đúng như lúc train.

### 3. Chấm test và so sánh

Checkpoint CNN + LSTM do B train theo định dạng riêng (không kèm vocab, tên khoá khác) cần chuyển về định dạng chung trước:

```bash
python -m model.convert_cnn_lstm   # storage/models/sources/best_model_cnn_lstm.zip -> storage/models/checkpoints/cnn_lstm/best.pt
```

Vocab của B (1191 token) được dựng lại từ train, khác `vocab.json` chung (1426) nhưng điểm vẫn so sánh được vì chấm trên câu đã giải mã.

Quy trình giống nhau cho mọi mô hình (notebook 03, phần 4):

1. **Chọn tham số giải mã trên val:** thử beam ∈ {1, 3, 5} × rep_penalty ∈ {1.0, 1.2, 1.5} bằng `--eval_only --split val`, lấy cấu hình có CIDEr val cao nhất. Kết quả ghi vào `storage/models/checkpoints/best_decode_<mô hình>.json`, bảng đầy đủ ở `storage/models/checkpoints/<run>/decode_grid_val.csv`.
2. **Chấm test đúng 1 lần** với cấu hình đã chọn:

```bash
# vd vit_s2 (beam 3, rep_penalty 1.2); cnn_trf: beam 3, rep_penalty 1.5; cnn_lstm: beam 5, rep_penalty 1.0
python -m training.train --data_dir storage/datasets/merged_clean --out_dir storage/models/checkpoints/vit_s2/test --init storage/models/checkpoints/vit_s2/best.pt \
    --eval_only --split test --beam 3 --rep_penalty 1.2

# Qwen3.5: greedy, quantize 4-bit lúc nạp (~1.9 GB VRAM)
python -m inference.qwen_caption --model Qwen/Qwen3.5-2B --lora storage/models/exports/qwen35_2b_lora --load_in_4bit \
    --split test --out_dir storage/models/checkpoints/qwen35_2b/test --version qwen35-2b-lora
python -m inference.qwen_caption --model Qwen/Qwen3.5-2B --load_in_4bit \
    --split test --out_dir storage/models/checkpoints/qwen35_2b_zeroshot/test --version qwen35-2b-zeroshot

python -m evaluation.compare --out storage/models/checkpoints/compare_test.md
```

Điểm trong repo chấm **theo âm tiết, bỏ dấu câu**, dùng để chọn checkpoint và so sánh nội bộ. Số liệu chính thức lấy từ script chấm của A. Tập test chỉ chấm **một lần** sau khi đã chốt tham số trên val.

### 4. Inference

```bash
python -m inference.caption --ckpt storage/models/checkpoints/vit_s2/best.pt anh.jpg
python -m inference.caption --ckpt storage/models/checkpoints/cnn_lstm/best.pt thu_muc_anh/ --mode detailed --n 3 --out ket_qua.json
python -m inference.qwen_caption --model Qwen/Qwen3.5-2B --lora storage/models/exports/qwen35_2b_lora --load_in_4bit anh.jpg
```

```python
from inference.caption import CaptionModel
m = CaptionModel("storage/models/checkpoints/vit_s2/best.pt")
m.caption(PIL.Image.open("anh.jpg"), length_mode="short", num_candidates=1)
# {"request_id", "model_version", "captions": [{"rank", "text", "confidence"}], "low_confidence", "latency_ms"}
```

### 5. Tìm ảnh bằng câu (`retrieval/`)

Cách làm "caption rồi so chữ": mỗi mô hình sinh 1 caption cho mỗi ảnh. Caption được nhúng bằng một text encoder tiếng Việt (mặc định `BAAI/bge-m3`) và lưu vào collection riêng của mô hình đó trong Qdrant. Câu truy vấn được nhúng bằng **đúng** text encoder đó rồi tìm láng giềng gần nhất. Mỗi mô hình là một "cổng" khai báo trong `config/models.yaml`.

```bash
# 1. Corpus caption captions/<mã>.jsonl (chọn 1 cách)
python -m retrieval.captions human                                    # câu người viết đầu tiên của mỗi ảnh (cận trên)
python -m retrieval.captions import storage/models/checkpoints/vit_s2/test/pred_test_beam3.json --model vit_trf   # dự đoán có sẵn (chỉ test)
python -m retrieval.caption_corpus --model vit_trf --ckpt storage/models/checkpoints/vit_s2/best.pt               # [GPU] toàn bộ 8.174 ảnh
python -m retrieval.caption_corpus --model vit_trf --ckpt storage/models/checkpoints/vit_s2/best.pt --n_captions 5  # [GPU] thêm n-best (xem dưới)
python -m retrieval.captions stats                                    # số ảnh đã có caption theo split

# 2. Nhúng + ghi vào vector DB (storage/vector_db/qdrant, Qdrant local); bị ngắt thì chạy lại đúng lệnh
python -m retrieval.index --model human vit_trf

# 3. Trạng thái cổng, tìm thử, chấm Recall@K / MRR / độ trễ trên test
python -m retrieval.registry
python -m retrieval.search "hai con chó chạy trên bãi biển" --model vit_trf --k 5
python -m retrieval.evaluate --models human vit_trf                  # -> results/retrieval_test.json + .md
python -m retrieval.evaluate --models vit_trf --reranker BAAI/bge-reranker-v2-m3   # chấm cả bước rerank
```

**Hai cách tăng chất lượng tìm (bật được độc lập):**

- **n-best caption**: `caption_corpus --n_captions 5` lưu thêm `"captions"` (5 câu khác nhau từ beam search, câu đầu
  giữ nguyên caption hiển thị). `retrieval.index --recreate` khi đó tạo collection multivector: mỗi caption 1 vector,
  điểm của ảnh là cosine với caption khớp nhất (MaxSim). Ảnh được tả theo nhiều cách hơn, và các ảnh trùng caption top-1
  vẫn tách được nhau. Qwen không có n-best nên vẫn 1 câu / ảnh.
- **Rerank** (mặc định TẮT): tìm vector lấy top 50 ứng viên, cross-encoder (vd `BAAI/bge-reranker-v2-m3`) đọc cùng lúc
  câu truy vấn và từng caption rồi xếp lại. Đo trên test, nó làm **giảm** recall ở mọi model (vit_trf R@10 47.0 → 41.5)
  và thêm ~100 ms: cross-encoder chấm "câu hỏi ↔ đoạn trả lời", không hợp với so 2 câu tả ảnh; bge-m3 làm tốt hơn.
  Giữ lại để thử reranker khác: `VIC_RERANKER=<tên>` (+ `VIC_RERANK_TOP`), request tắt riêng bằng `"rerank": false`;
  chạy offline thì tải trước bằng `retrieval.restore --fetch_encoder --reranker <tên>`. Kết quả luôn có `dense_score`,
  `rerank_score`, `matched_caption` (2 trường sau null khi không rerank).

```python
from retrieval.search import Retriever
r = Retriever()                       # hoặc Retriever(url="http://localhost:6333") khi chạy Qdrant server
r.ports()                             # mọi cổng + trạng thái closed / indexing / partial / open (cho dropdown)
r.search("một người đàn ông đi xe máy trên phố", model="vit_trf", k=10)
# {"query", "model", "text_encoder", "reranker", "k", "results": [{"rank", "image_id", "file_name", "score",
#   "dense_score", "rerank_score", "caption", "matched_caption", "split", "source"}],
#   "latency_ms": {"encode", "search", "rerank", "total"}}
r = Retriever(reranker="BAAI/bge-reranker-v2-m3")   # bật rerank (mặc định tắt); r.search(..., rerank=False)
```

- Chạy thử offline, không tải model nào: thêm `--text_encoder hash` vào `index` / `evaluate`.
- Mã mô hình phải có trong `config/models.yaml`, gõ nhầm (vd `vit-trf`) sẽ bị từ chối. Cổng chỉ phủ một phần ảnh (vd chỉ nhập dự đoán test) có trạng thái `partial`, vẫn tìm được.
- Qdrant local chỉ cho **một** process mở thư mục DB: đang chạy API thì dừng API rồi mới index, hoặc dùng Qdrant server.
  Ở chế độ local, lần tìm đầu nạp cả collection vào RAM (~170 MB / collection 5 caption × 8k ảnh) rồi tìm bằng numpy.
- `qdrant-client` cố định 1.20.0: DB local lưu dạng pickle nên máy dựng DB và máy đọc DB phải cùng version.
- Khi tầng model của A có module `model.registry`, retrieval tự dùng nó; chưa có thì dùng adapter tạm chạy code trong repo. Kiểm tra: `python -m retrieval.ports --check --text_encoder hash`.

### 6. Ứng dụng tìm ảnh (`api/` + `web/`)

Cần: đã index ít nhất 1 cổng (mục 5), Node 20+ cho giao diện. Thiết kế chi tiết: `docs/PLAN_C_api.md`.

```bash
pip install -r requirements-api.txt
python -m api.thumbnails                         # 1 lần: ảnh thu nhỏ -> storage/cache/thumbs/ (~1 phút)
cd web && npm ci && npm run build && cd ..       # giao diện -> web/dist
uvicorn api.main:app --port 8000                 # giao diện: http://localhost:8000   API: http://localhost:8000/docs
```

Khi sửa giao diện: chạy `uvicorn api.main:app --reload --port 8000` ở một cửa sổ, `cd web && npm run dev` ở cửa sổ khác
(http://localhost:5173, tự chuyển `/api` sang :8000). Đổi schema ở `api/schemas.py` thì chạy `npm run gen:api` để sinh lại
`docs/openapi.json` + `web/src/api/schema.d.ts`; `npm run build` báo lỗi nếu giao diện lệch hợp đồng.

**Bằng Docker** (không cần Python / Node trên máy, chỉ cần `storage/datasets/merged_clean/` và `captions/*.jsonl`):

```bash
docker compose up -d qdrant                      # vector DB server (Qdrant v1.20.3)
docker compose --profile index run --rm indexer  # nạp captions/*.jsonl vào Qdrant; lần đầu tải bge-m3 (~2,3 GB)
docker compose up -d app                         # http://localhost:8000 (đổi cổng: VIC_PORT=8080 docker compose up -d app)
```

- `indexer` mặc định nạp `human cnn_lstm cnn_trf vit_trf qwen`. Nạp riêng 1 model: thêm `--model qwen` vào cuối lệnh.
  Chạy trên CPU, khoảng 18 caption/giây (máy 8 nhân): ~8 phút mỗi model 8.174 ảnh. Bị ngắt thì chạy lại đúng lệnh,
  nó chạy tiếp từ chỗ dừng.
- Có `storage/vector_db/vector_db.zip` thì thay bước `indexer` bằng `docker compose --profile restore run --rm restore`: chép vector từ zip
  vào Qdrant (~30 giây thay vì ~40 phút nhúng lại), kèm tải bge-m3 vào `hf_cache`. Hoặc gộp cả 3 bước: `python -m pipeline docker`.
- `app` chạy offline (`HF_HUB_OFFLINE=1`), dùng encoder `indexer` đã tải vào volume `hf_cache`, nên phải chạy `indexer` trước.
- Sau khi `indexer` đã tải xong encoder, `app` chạy song song với `indexer` được: model đang nạp hiện "đang nạp x%, còn
  khoảng y phút", các model khác vẫn tìm bình thường.
- RAM đo được: `app` khoảng 0,8 GB, `indexer` khoảng 2,2 GB khi đang nhúng, Qdrant khoảng 80 MB.
- Tìm lại từ đầu: `docker compose down -v` (xoá cả vector DB, tiến độ và encoder đã tải).

```bash
pytest                                           # API (41 test)
cd web && npm test                               # thành phần giao diện (Vitest)
cd web && npm run build && npm run e2e           # đầu-cuối (Playwright) trên backend thật + DB giả 12 ảnh
```

### 7. Một lệnh cho cả pipeline (`pipeline.py`)

DB dựng trên GPU (Kaggle / Colab) được nén thành `vector_db.zip` rồi mang về `storage/vector_db/`. `pipeline.py` nối các bước ở mục 5 và 6
thành một lệnh. Bước nào đã xong thì tự bỏ qua, chạy lại bao nhiêu lần cũng được.

```bash
python -m pipeline                 # check -> restore -> eval -> thumbs -> web -> test
python -m pipeline --serve         # như trên, xong thì chạy app: http://localhost:8000
python -m pipeline serve           # chỉ chạy app
python -m pipeline restore eval    # chỉ vài bước
python -m pipeline --skip test     # bỏ bước
python -m pipeline docker          # Docker: build -> qdrant -> restore -> app
python -m pipeline pack            # đóng gói storage/ để chép sang máy khác (--full: cả storage/)
```

| Bước | Làm gì | Bỏ qua khi |
| :-- | :-- | :-- |
| `check` | có đủ `storage/datasets/merged_clean`, `captions/<model>.jsonl`, `storage/vector_db/vector_db.zip`, thư viện, `qdrant-client` 1.20.0 | — |
| `restore` | `python -m retrieval.restore`: kiểm tra từng collection (caption khớp `captions/`, ảnh khớp `storage/datasets/merged_clean`, vector chuẩn hoá) rồi mới thay `storage/vector_db/qdrant/`; bản cũ đổi tên `qdrant.bak-<giờ>` | `qdrant/` đã nạp đúng zip này (so sha256) |
| `eval` | `retrieval.evaluate` trên test -> `results/retrieval_local.{json,md}`, so Recall@K / MRR với `results/retrieval/retrieval_test.json` đã commit | — |
| `thumbs` | `api.thumbnails` -> `storage/cache/thumbs/` | đã đủ ảnh |
| `web` | `npm ci` + `npm run build` -> `web/dist` | bản build mới hơn mã nguồn |
| `test` | `pytest` + `npm test` | — |

`retrieval.restore` dùng riêng được:

```bash
python -m retrieval.restore --check                       # chỉ kiểm tra zip, không ghi gì
python -m retrieval.restore                               # storage/vector_db/vector_db.zip -> storage/vector_db/qdrant
python -m retrieval.restore --url http://localhost:6333   # -> Qdrant server
```

- Zip bị từ chối vì "lệch captions/..." nghĩa là caption đã được sinh lại sau khi dựng zip. Dựng lại zip, hoặc nhúng lại trên
  máy này: `python -m retrieval.index --model <mã>`.
- Đang chạy API (Qdrant local) thì `restore` từ chối thay DB. Dừng API rồi chạy lại.
- Dựng zip trên Kaggle / Colab: sau `retrieval.index`, nén **nội dung** thư mục DB (`cd vector_db && zip -r ../vector_db.zip .`), mang về `storage/vector_db/vector_db.zip`.
  Zip có thư mục bọc ngoài cũng đọc được.

## Thêm mô hình mới

1. Viết class trong `model/` có cùng interface: `forward(pixel_values, ids, img_index)`, `greedy()`, `beam_search()`, `set_trainable_encoder()`, `save()` / `load()`, thuộc tính `config["encoder_name"]`, và `save()` ghi `"arch"`.
2. Đăng ký trong `model/factory.py` (`ARCHS`, `DEFAULT_ENCODER`, `model_version`) và thêm nhánh tạo mô hình trong `training/train.py` (`new_model`).
3. Thêm bộ tham số train `config/train/<tên>.yaml`.
4. Muốn dùng để tìm ảnh: thêm 1 mục vào `config/models.yaml`.

Train, chấm điểm, so sánh, `caption()` và tìm ảnh sẽ dùng được ngay.
