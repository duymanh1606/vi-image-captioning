# Mô hình chính ViT + Transformer decoder: kế hoạch và hướng dẫn chạy (người C)

> Phạm vi: T12 (huấn luyện), T13 (hậu xử lý), T14 (giải mã + `caption()`), T15 (tối ưu tốc độ), T16 (phiên bản + model card), và bản đối chứng CNN + Transformer.
> Cập nhật: 18/11/2026
>
> Ghi chú 30/11/2026: hướng dẫn Colab ở mục 4 đã được thay bằng `notebooks/03_train_colab.ipynb` (xem README).
> Trên Drive kết quả vẫn nằm trong `vietcaption/runs/` (`{RUNS}`); trên máy local là `checkpoints/`.

---

## 1. Hiện trạng repo và dữ liệu

### Dữ liệu: **chưa có trong máy**

Repo trên máy **không có thư mục `data/`**. Thư mục này nằm trong `.gitignore` nên không đi theo git. Theo output đã lưu, notebook `02_prepare_data.ipynb` **đã được chạy thành công trên máy của một thành viên khác**. Kết quả là bộ `data/merged_clean` (UIT-ViIC + KTVIC, nén thành `merged_clean.zip` khoảng 560 MB):

| Split | Số ảnh | Số caption | Ghi chú |
| :-- | --: | --: | :-- |
| train | 6.084 | 30.401 | UIT-ViIC 2.695 + KTVIC 3.392 (trước lọc) |
| val | 1.301 | 6.499 | KTVIC val tách 10% từ train |
| test | 789 | 3.945 | |

- Mỗi ảnh khoảng 5 caption. Caption dài trung bình khoảng 12 âm tiết, 99% ngắn hơn 19 âm tiết.
- Ảnh đã được thu nhỏ về cạnh dài 448 px, lưu JPEG.
- Định dạng COCO: `captions_{train,val,test}.json` (`images[]` gồm `id`, `file_name`, `source`; `annotations[]` gồm `image_id`, `caption`) và thư mục `images/`.

**Cách lấy dữ liệu (chọn 1):**
1. **Nhanh nhất:** xin bạn đã chạy notebook 02 file `merged_clean.zip`, rồi bỏ vào Google Drive.
2. **Tự tạo:** chạy `notebooks/02_prepare_data.ipynb` ngay trên Colab. Notebook tự tải từ Google Drive/GitHub/COCO. Xong thì copy file zip vào Drive để lần sau dùng lại.

**Còn thiếu:** COCO bản dịch tiếng Việt để tiền huấn luyện (T02 của A) và golden set 200 ảnh (T04 của A). Trong lúc chờ, dùng tập **test** để chấm.

### Code có sẵn

| File | Tình trạng | Dùng cho phần của C? |
| :-- | :-- | :-- |
| `model/tokenizer.py` | `Vocab`: tách âm tiết, chữ thường, `min_freq=3`, token `<pad>=0 <bos>=1 <eos>=2 <unk>=3` | **Có.** Đây là tokenizer chung (MR-02) |
| `model/embedding.py` | `CaptionEmbedding`: token + vị trí, `max_len=32` | **Có.** Decoder dùng lại |
| `evaluation/metrics.py` | BLEU-1/4, CIDEr theo âm tiết + `evaluate()`, dùng chung cho mọi mô hình | **Có.** Số chính thức vẫn lấy từ T06 của A |
| `model/cnn_lstm.py` | Baseline CNN + LSTM attention của B, cùng interface với `ViTTransformerCaptioner` | Dùng để so sánh (cùng `training/train.py`) |

### Code mới cho phần của C (đã chạy thử trên dữ liệu giả)

| File | Nội dung | Task |
| :-- | :-- | :-- |
| `model/vit_transformer.py` | `ViTTransformerCaptioner`: CLIP ViT-B/16 (hoặc ResNet-101) + Transformer decoder, đóng băng/mở encoder, greedy, beam search + repetition penalty, lưu/nạp | T12, T14 |
| `training/train.py` | Huấn luyện 2 giai đoạn, AMP fp16, chấm BLEU/CIDEr trên val mỗi epoch, lưu `best.pt` / `last.pt`, chạy tiếp được khi bị ngắt, `--eval_only` xuất dự đoán cho A | T12, T14 |
| `inference/postprocess.py` | Chuẩn câu, lọc từ cấm (`banned_words.txt`), cờ tin cậy thấp | T13 |
| `inference/caption.py` | `CaptionModel.caption(image, length_mode, num_candidates)` trả JSON đúng interface mục 2, nạp được checkpoint của mọi mô hình | T14 |

---

## 2. Kiến trúc

```
ảnh 224x224 ──► CLIP ViT-B/16 (pretrained) ──► 197 vector x 768 ──► Linear + LayerNorm ──► memory (197 x 512)
                                                                                              │ cross-attention
<bos> một người đàn ông ... ──► CaptionEmbedding ──► 4 x TransformerDecoderLayer (causal mask) ──► Linear ──► token tiếp theo
```

- **Encoder:** dùng trọng số pretrained, không tự huấn luyện từ đầu. Giai đoạn 1 đóng băng toàn bộ; giai đoạn 2 mở 4 lớp cuối với learning rate nhỏ.
- **Decoder:** tự viết, khởi tạo ngẫu nhiên. d_model 512, 8 head, 4 lớp, khoảng 20 triệu tham số.
- **Tăng tốc:** mỗi batch lấy N ảnh kèm toàn bộ caption của chúng. Encoder chạy 1 lần cho mỗi ảnh, rồi dùng chung cho khoảng 5 caption.
- **Bản đối chứng:** `--encoder resnet101` cho ra **CNN + Transformer**, cùng decoder. Dùng để so sánh công bằng với CNN + LSTM của B.

---

## 3. Các bước hoàn thành

Đánh dấu `[x]` khi xong. Cột "Xong khi" là tiêu chí nghiệm thu.

| # | Việc | Task | Xong khi |
| :-- | :-- | :-- | :-- |
| 0 | [ ] Chốt với A, B: interface `CaptionModel` + JSON; tokenizer chung là `model/tokenizer.py`; vocab dựng từ train (nếu có COCO dịch thì dựng từ **cả hai**) | T01 | Có file interface + stub trên git |
| 1 | [ ] Đưa `merged_clean.zip` lên Drive; đẩy code mới lên nhánh git | — | Colab giải nén được dữ liệu và clone được code |
| 2 | [ ] Chạy thử nhanh (`--limit 64 --epochs 1`) | — | Chạy hết không lỗi, có `best.pt` |
| 3 | [ ] **Giai đoạn 1:** đóng băng encoder, huấn luyện decoder khoảng 15 epoch | T12 | CIDEr val thôi tăng; có `{RUNS}/vit_s1/best.pt` |
| 4 | [ ] **Giai đoạn 2:** mở 4 lớp cuối ViT, khoảng 5 epoch, lr encoder 1e-5 | T12 | CIDEr val cao hơn giai đoạn 1; nếu không, giữ bản giai đoạn 1 |
| 5 | [ ] *(khi A có COCO dịch)* tiền huấn luyện trên COCO dịch, rồi tinh chỉnh lại bước 3–4 bằng `--init` | T12 | So sánh có và không có tiền huấn luyện |
| 6 | [ ] Chỉnh giải mã trên **val**: `--beam 3`, `--rep_penalty` 1.0/1.2/1.5; xem câu ở 2 chế độ Ngắn/Chi tiết | T14 | Chọn được bộ tham số; chấm **test** một lần; gửi `pred_test_beam3.json` cho A |
| 7 | [ ] Bản đối chứng **CNN + Transformer** (`--encoder resnet101`, nên đổi đúng CNN mà B dùng) | — | Có thêm 1 dòng trong bảng so sánh của A (T17) |
| 8 | [ ] Hoàn thiện T13: điền `inference/banned_words.txt`; chọn ngưỡng `LOW_CONF_THRESHOLD` theo phân bố confidence trên val; giao cho B | T13 | B gọi được `postprocess()` trong `caption()` của baseline |
| 9 | [ ] T15: FP16, ONNX (tách encoder và 1 bước decoder), INT8; đo p95 trên GPU 6 GB và CPU cho **cả 2 mô hình**; nhờ A chấm lại sau khi lượng tử hoá | T15 | Bảng p95 + điểm trước/sau tối ưu |
| 10 | [ ] T16: cấu hình chọn phiên bản + hoàn tác trong API của B; viết model card | T16 | Đổi phiên bản bằng file cấu hình, không phải sửa code |

**Thứ tự ưu tiên:** 0 → 1 → 2 → 3 → 6 (đủ để có `caption()` chạy được) → 4 → 7 → 8 → 9 → 10. Bước 5 làm khi A có dữ liệu.

---

## 4. Chạy trên Google Colab

### 4.1 Chuẩn bị một lần (trên máy)

1. Đẩy code mới lên một nhánh riêng:
   ```bash
   git checkout -b c-vit-transformer
   git add model/ training/ evaluation/ inference/ notebooks/ docs/
   git commit -m "C: mô hình ViT + Transformer decoder, script train, caption()"
   git push -u origin c-vit-transformer
   ```
2. Trên Google Drive, tạo thư mục `MyDrive/vietcaption/` và bỏ `merged_clean.zip` vào đó.

### 4.2 Các cell trên Colab

Vào **Runtime → Change runtime type → T4 GPU**, rồi chạy lần lượt:

```python
# Cell 1: kiểm tra GPU + gắn Drive
!nvidia-smi
from google.colab import drive
drive.mount('/content/drive')
```

```python
# Cell 2: lấy code (repo private thì dùng https://<token>@github.com/...)
!git clone -b c-vit-transformer https://github.com/duymanh1606/vi-image-captioning.git /content/vi-image-captioning
%cd /content/vi-image-captioning
!pip install -q pycocoevalcap
!pip list 2>/dev/null | grep -E "^(torch|torchvision|transformers) "   # ghi lại version để B cài giống khi chạy API
```

```python
# Cell 3: dữ liệu -> data/merged_clean (copy từ Drive vào ổ của Colab để đọc nhanh hơn)
!mkdir -p data/merged_clean
!cp /content/drive/MyDrive/vietcaption/merged_clean.zip /content/
!unzip -q -o /content/merged_clean.zip -d data/merged_clean
!ls data/merged_clean | head; ls data/merged_clean/images | wc -l    # mong đợi khoảng 8.174 ảnh
```

```python
# Cell 4: tạo vocab chung (bỏ qua nếu A đã gửi vocab.json -> chép vào data/merged_clean/)
!python -m model.tokenizer
```

```python
# Cell 5: chạy thử nhanh (vài phút, lần đầu phải tải CLIP khoảng 600 MB) - phải chạy hết không lỗi
!python -m training.train --data_dir data/merged_clean --out_dir /content/smoke --limit 64 --epochs 1 --batch_size 16
```

```python
# Cell 6: GIAI ĐOẠN 1 - đóng băng encoder. Checkpoint lưu thẳng vào Drive
RUNS = "/content/drive/MyDrive/vietcaption/runs"
!python -m training.train --data_dir data/merged_clean --out_dir {RUNS}/vit_s1 \
    --epochs 15 --batch_size 32 --lr 3e-4
```

```python
# Cell 7: GIAI ĐOẠN 2 - mở 4 lớp cuối của ViT
!python -m training.train --data_dir data/merged_clean --out_dir {RUNS}/vit_s2 \
    --init {RUNS}/vit_s1/best.pt --unfreeze_last 4 --epochs 5 --lr 1e-4 --enc_lr 1e-5 --warmup 200
```

```python
# Cell 8: chấm test bằng beam search + xuất dự đoán cho A
!python -m training.train --data_dir data/merged_clean --out_dir {RUNS}/vit_s2 \
    --init {RUNS}/vit_s2/best.pt --eval_only --split test --beam 3 --rep_penalty 1.2
# -> {RUNS}/vit_s2/metrics_test_beam3.json và pred_test_beam3.json
```

```python
# Cell 9: thử caption() trên 1 ảnh (đúng JSON interface)
import glob
img = sorted(glob.glob("data/merged_clean/images/*.jpg"))[0]
!python -m inference.caption --ckpt {RUNS}/vit_s2/best.pt "{img}" --mode short --n 3
from IPython.display import Image; Image(img, width=320)
```

```python
# Cell 10 (tuỳ chọn): bản đối chứng CNN + Transformer (cùng ResNet-101 với baseline CNN + LSTM)
!python -m training.train --data_dir data/merged_clean --out_dir {RUNS}/cnn_trf \
    --encoder resnet101 --epochs 15 --batch_size 32 --lr 3e-4
```

### 4.3 Khi Colab bị ngắt giữa chừng

Chạy lại cell 1 đến 4, rồi chạy **đúng lệnh đang dở**, thêm `--resume`:

```python
!python -m training.train --data_dir data/merged_clean --out_dir {RUNS}/vit_s1 \
    --epochs 15 --batch_size 32 --lr 3e-4 --resume {RUNS}/vit_s1/last.pt
```

### 4.4 Đọc kết quả

- Mỗi epoch in `== epoch k val {BLEU-1, BLEU-4, CIDEr, train_loss} | ví dụ: ...` và ghi vào `log.jsonl`.
- `best.pt` là checkpoint có **CIDEr val cao nhất**. Đây là bản gửi A chấm golden set (T06) trước khi đưa vào cấu hình T16.
- Điểm trong script được chấm **theo âm tiết, bỏ dấu câu** và chỉ dùng để chọn checkpoint. **Con số chính thức trong báo cáo lấy từ script T06 của A**, có thể chấm theo từ (pyvi).

---

## 5. Tham số gợi ý

| Tham số | Giai đoạn 1 | Giai đoạn 2 | Ghi chú |
| :-- | :-- | :-- | :-- |
| `--epochs` | 15 | 5 | Dữ liệu nhỏ (khoảng 6 nghìn ảnh), dễ overfit; xem CIDEr val |
| `--batch_size` (số ảnh) | 32 | 32 | Thiếu VRAM thì giảm xuống 16 |
| `--lr` (decoder) | 3e-4 | 1e-4 | Warmup + cosine |
| `--enc_lr` | — | 1e-5 | Lớn hơn dễ làm hỏng đặc trưng CLIP |
| `--unfreeze_last` | 0 | 4 | Thử 2/4/6 nếu còn thời gian |
| `--label_smoothing` | 0.1 | 0.1 | |
| `--rep_penalty` (khi chấm) | | | Thử 1.0 / 1.2 / 1.5 trên val |

**Dấu hiệu cần xử lý:**
- `train_loss` giảm mà CIDEr val giảm: overfit. Dừng sớm, hoặc tăng dropout / giảm số epoch.
- Câu lặp từ: tăng `rep_penalty`.
- Câu na ná nhau cho mọi ảnh: decoder chưa học được ảnh. Kiểm tra lại dữ liệu, tăng số epoch giai đoạn 1.

---

## 6. Phần sau: T15 tối ưu tốc độ (gợi ý, chưa chạy thử)

```python
# Đo p95 bằng caption() (FP32 vs FP16) trên 100 ảnh
import time, numpy as np, torch, glob
from PIL import Image
from inference.caption import CaptionModel
m = CaptionModel(f"{RUNS}/vit_s2/best.pt")
imgs = sorted(glob.glob("data/merged_clean/images/*.jpg"))[:100]
def p95(model):
    t = [model.caption(Image.open(p))["latency_ms"] for p in imgs]
    return np.percentile(t, 95)
print("fp32 p95 ms:", p95(m))
m.model.half()            # FP16 trên GPU
m.transform.transforms.append(lambda x: x.half())
print("fp16 p95 ms:", p95(m))
```

ONNX: beam search là vòng lặp Python, nên export **2 phần riêng**: `model.encode(pixel_values)` và `model.decode(ids, memory)` (khai báo `dynamic_axes` cho độ dài chuỗi và số beam), rồi viết lại vòng lặp beam trên `onnxruntime`. INT8: `onnxruntime.quantization.quantize_dynamic` cho decoder. Sau khi tối ưu nhớ nhờ A chấm lại.

---

## 7. Cần thống nhất với nhóm

| Với | Nội dung |
| :-- | :-- |
| A | Vocab dựng từ tập nào (nếu có COCO dịch thì phải dựng từ cả hai **trước khi** B và C bắt đầu train); danh sách từ cấm; khi nào có golden set |
| A | Gửi `pred_*.json` (định dạng `[{"image_id", "caption"}]`) cho A chấm chính thức |
| B | Baseline dùng CNN nào (để bản đối chứng CNN + Transformer dùng đúng CNN đó); baseline có dùng beam 3 không (để so sánh công bằng) |
| B | Version `torch` / `transformers` trên server API phải **giống Colab** khi nạp checkpoint (tên tham số CLIP khác nhau giữa transformers 4.x và 5.x) |
| Cả nhóm | Pipeline đã gộp: `python -m training.train --arch {cnn_lstm,vit_trf}`, notebook Colab chung `notebooks/03_train_colab.ipynb` (xem README) |
