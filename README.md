# vi-image-captioning

Sinh mô tả ảnh tiếng Việt trên UIT-ViIC + KTVIC, và tìm ảnh bằng câu tiếng Việt dựa trên caption sinh ra. 4 mô hình
được so sánh trên cùng dữ liệu và cùng cách chấm (`evaluation.metrics`):

| Mô hình | Cách train | Encoder | Decoder | Vai trò |
| :-- | :-- | :-- | :-- | :-- |
| CNN + LSTM | `--arch cnn_lstm` | ResNet-101 | LSTM + Bahdanau attention | baseline |
| ViT + Transformer | `--arch vit_trf` | CLIP ViT-B/16 | Transformer decoder 4 lớp | mô hình chính |
| CNN + Transformer | `--arch vit_trf --encoder resnet101` | ResNet-101 | Transformer decoder 4 lớp | đối chứng decoder |
| Qwen3.5-2B + LoRA | notebook 04 (Unsloth) | vision encoder Qwen3.5 (đóng băng) | Qwen3.5 LM + LoRA r=16 | đối chứng VLM |

## Kết quả

Sinh caption trên tập test (789 ảnh, 3.945 caption tham chiếu), cấu hình giải mã chọn trên val:

| Mô hình | Giải mã | BLEU-1 | BLEU-4 | CIDEr |
| :-- | :-- | --: | --: | --: |
| Qwen3.5-2B + LoRA | greedy, 4-bit | 0,790 | 0,472 | **1,631** |
| ViT + Transformer | beam 3, rep_penalty 1.2 | 0,744 | 0,452 | 1,484 |
| CNN + Transformer | beam 3, rep_penalty 1.5 | 0,674 | 0,349 | 1,096 |
| CNN + LSTM | beam 5, rep_penalty 1.5 | 0,687 | 0,357 | 1,042 |

Tìm ảnh bằng câu trên tập test (789 ảnh, 3.156 truy vấn là caption người viết, text encoder `BAAI/bge-m3`):

| Corpus | Caption / ảnh | R@1 | R@10 | MRR |
| :-- | --: | --: | --: | --: |
| human (cận trên) | 1 | 29,6 | **56,8** | 38,8 |
| qwen | 1 | 20,6 | 49,9 | 30,7 |
| vit_trf | 5 | 14,3 | 47,0 | 25,0 |
| cnn_trf | 5 | 8,2 | 32,2 | 16,1 |
| cnn_lstm | 5 | 4,1 | 21,6 | 10,4 |

Hàng CNN + LSTM là bản train bằng `training.train` (14/12/2026). Số đầy đủ (log từng epoch, grid giải mã trên val, file
metrics test, độ trễ): [`results/captioning/`](results/captioning/) và [`results/retrieval/`](results/retrieval/).

## Cấu trúc

```
notebooks/    01 EDA · 02 chuẩn bị dữ liệu · 03 train trên Colab · 04 fine-tune LoRA Qwen3.5 · 05c cập nhật cổng cnn_lstm (Kaggle)
model/        tokenizer (vocab chung), encoder ảnh, CNN-LSTM, ViT-Transformer, factory
training/     dữ liệu + train.py (train / resume / eval cho 3 mô hình tự train)
evaluation/   BLEU-1/4, CIDEr theo âm tiết; compare.py gom kết quả thành bảng
inference/    CaptionModel.caption() -> JSON; qwen_caption.py chạy Qwen3.5 local
retrieval/    tìm ảnh bằng câu: corpus caption, text encoder, Qdrant, search, evaluate, restore
api/ web/     FastAPI + giao diện React (Tìm kiếm, So sánh)
config/       YAML: app.yaml, models.yaml, train/*.yaml (xem config/README.md)
pipeline.py   1 lệnh từ vector_db.zip tới app chạy được
tests/        pytest (DB giả, encoder hash, không cần mạng / GPU)
```

Dữ liệu ngoài git nằm trong **`storage/`** (`datasets/`, `models/`, `vector_db/`, `cache/`; mỗi thư mục có README).
Đổi chỗ: `VIC_STORAGE=/đường/dẫn`. Trên git chỉ có `captions/<model>.jsonl`, `results/captioning/` và
`results/retrieval/`.

**Cấu hình:** tham số dòng lệnh > biến môi trường `VIC_*` > `config/*.yaml`. Sửa YAML rồi khởi động lại API là có hiệu
lực (Docker: `docker compose restart app`).

Mọi lệnh chạy **từ gốc repo** dạng `python -m <package>.<module>`.

## 1. Cài đặt và dữ liệu

Cài torch bản CUDA theo pytorch.org, rồi:

```bash
pip install -r requirements-infer.txt -r requirements-retrieval.txt
# chạy notebooks/02_prepare_data.ipynb -> storage/datasets/merged_clean/
python -m model.tokenizer          # -> vocab.json dùng chung
```

## 2. Huấn luyện

Trên Colab: `notebooks/03_train_colab.ipynb`. Trên máy có GPU:

```bash
pip install -r requirements-train.txt
python -m training.train --config config/train/vit_s1.yaml
python -m training.train --config config/train/vit_s2.yaml     # mở 4 khối cuối ViT, khởi tạo từ vit_s1
python -m training.train --config config/train/cnn_trf.yaml    # tương tự: cnn_lstm.yaml
```

Gõ thêm tham số để ghi đè YAML. Chạy thử: `--limit 64 --epochs 1 --out_dir /tmp/smoke`. Bị ngắt: thêm
`--resume <out_dir>/last.pt`. `best.pt` = CIDEr val cao nhất.

Qwen3.5 + LoRA: `notebooks/04_finetune_colab.ipynb`, tải adapter về `storage/models/exports/qwen35_2b_lora/`.

## 3. Chấm test

Chọn beam / rep_penalty trên val (notebook 03, phần 4 → `best_decode_<mô hình>.json`), rồi chấm test **đúng 1 lần**:

```bash
python -m training.train --data_dir storage/datasets/merged_clean --init storage/models/checkpoints/vit_s2/best.pt \
    --out_dir storage/models/checkpoints/vit_s2/test --eval_only --split test --beam 3 --rep_penalty 1.2
python -m inference.qwen_caption --model Qwen/Qwen3.5-2B --lora storage/models/exports/qwen35_2b_lora --load_in_4bit \
    --split test --out_dir storage/models/checkpoints/qwen35_2b/test --version qwen35-2b-lora
python -m evaluation.compare --out storage/models/checkpoints/compare_test.md
python -m evaluation.bootstrap    # khoảng tin cậy 95% của CIDEr test và chênh lệch giữa các mô hình
```

Điểm trong repo chấm theo âm tiết, bỏ dấu câu, dùng để so sánh nội bộ.

## 4. Inference

```bash
python -m inference.caption --ckpt storage/models/checkpoints/vit_s2/best.pt anh.jpg
python -m inference.caption --ckpt storage/models/checkpoints/cnn_lstm/best.pt thu_muc/ --mode detailed --n 3 --out kq.json
```

## 5. Tìm ảnh bằng câu (`retrieval/`)

Mỗi mô hình sinh caption cho mọi ảnh; caption được nhúng bằng `BAAI/bge-m3` vào collection riêng trong Qdrant. Câu
truy vấn nhúng bằng cùng encoder rồi tìm láng giềng gần nhất. Mỗi mô hình là một "cổng" trong `config/models.yaml`.

Corpus trong `captions/` được dựng bằng các lệnh dưới đây, chạy trên Kaggle (GPU T4). Beam và rep_penalty lấy từ
`results/captioning/best_decode_*.json` (cấu hình chọn trên val, giống lúc chấm test). Caption top-1 không trùng hẳn
file chấm test (khoảng 82–85% ảnh test trùng), vì `CaptionModel` dùng chế độ `short` và hậu xử lý `inference/postprocess.py`:

```bash
CK=storage/models/checkpoints
python -m retrieval.captions human                 # 1 câu / ảnh: câu người viết đầu tiên (cận trên)
python -m retrieval.caption_corpus --model vit_trf  --ckpt $CK/vit_s2/best.pt   --beam 3 --rep_penalty 1.2 --n_captions 5
python -m retrieval.caption_corpus --model cnn_trf  --ckpt $CK/cnn_trf/best.pt  --beam 3 --rep_penalty 1.5 --n_captions 5
python -m retrieval.caption_corpus --model cnn_lstm --ckpt $CK/cnn_lstm/best.pt --beam 5 --rep_penalty 1.5 --n_captions 5
python -m retrieval.caption_corpus --model qwen --qwen Qwen/Qwen3.5-2B --lora storage/models/exports/qwen35_2b_lora \
    --load_in_4bit                                 # greedy, 1 câu / ảnh (Qwen không có n-best)
python -m retrieval.index --model human vit_trf cnn_trf cnn_lstm qwen --recreate   # nhúng vào DB
```

`cnn_lstm` được dựng lại sau bằng `notebooks/05c_update_cnn_lstm.ipynb` (cùng lệnh, checkpoint mới). Các lệnh khác:

```bash
python -m retrieval.registry                                                       # trạng thái các cổng
python -m retrieval.search "hai con chó chạy trên bãi biển" --model vit_trf --k 5
python -m retrieval.evaluate --models human vit_trf                                # Recall@K, MRR, độ trễ trên test
```

- **n-best** (`--n_captions 5`): mỗi ảnh 5 caption, điểm ảnh = cosine với caption khớp nhất (MaxSim).
- **Rerank** bằng cross-encoder (mặc định tắt, `VIC_RERANKER=<tên>`): đo trên test thì làm giảm recall
  (vit_trf R@10 47,0 → 40,8), giữ lại để thử reranker khác.
- Chạy offline không tải model: `--text_encoder hash`.
- Qdrant local chỉ cho một process mở DB: dừng API trước khi index, hoặc dùng Qdrant server.

## 6. Ứng dụng (`api/` + `web/`)

```bash
python -m pipeline --serve         # check -> restore vector_db.zip -> eval -> thumbs -> web -> test, rồi chạy app
python -m pipeline serve           # chỉ chạy app: http://localhost:8000 (API: /docs)
python -m pipeline docker          # Docker: build -> qdrant -> restore -> app
python -m pipeline pack            # đóng gói storage/ để chép sang máy khác (--full: cả dữ liệu gốc)
```

Bước đã xong thì tự bỏ qua; chọn bước: `python -m pipeline restore eval`, bỏ bước: `--skip test`.
`restore` kiểm tra zip khớp `captions/` trước khi thay DB; `eval` đối chiếu recall với `results/retrieval/` đã commit.

Docker từng bước (cần `storage/datasets/merged_clean/`, `captions/` và `storage/vector_db/vector_db.zip`):

```bash
docker compose up -d qdrant
docker compose --profile restore run --rm restore   # không có zip: --profile index run --rm indexer (~8 phút/model, CPU)
docker compose up -d app                            # đổi cổng: VIC_PORT=8080
```

App (Docker hay `pipeline serve`) luôn mở ở **http://localhost:8000**: API phục vụ luôn bản build `web/dist`.

Chỉ khi **sửa giao diện** mới cần Vite dev server (tự tải lại khi sửa code, không có trong Docker):
`uvicorn api.main:app --reload` ở một cửa sổ, `cd web && npm run dev` ở cửa sổ khác, rồi mở http://localhost:5173
(`/api` được chuyển sang :8000). Đổi `api/schemas.py` thì chạy `npm run gen:api`. Kiểm thử: `pytest`,
`cd web && npm test && npm run e2e`.

## Thêm mô hình mới

1. Class trong `model/` cùng interface (`forward`, `greedy`, `beam_search`, `set_trainable_encoder`, `save`/`load`).
2. Đăng ký trong `model/factory.py` và `new_model` của `training/train.py`.
3. Thêm `config/train/<tên>.yaml`; muốn dùng để tìm ảnh thì thêm 1 mục vào `config/models.yaml`.
