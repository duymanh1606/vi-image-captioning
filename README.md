# vi-image-captioning

Sinh mô tả ảnh tiếng Việt trên UIT-ViIC + KTVIC. Nhóm so sánh 3 mô hình, dùng chung dữ liệu, tokenizer, cách chấm điểm và hàm `caption()`:

| Mô hình | `--arch` | Encoder | Decoder | Vai trò |
| :-- | :-- | :-- | :-- | :-- |
| CNN + LSTM | `cnn_lstm` | ResNet-101 | LSTM + Bahdanau attention | baseline (B) |
| ViT + Transformer | `vit_trf` | CLIP ViT-B/16 | Transformer decoder 4 lớp | mô hình chính (C) |
| CNN + Transformer | `vit_trf --encoder resnet101` | ResNet-101 | Transformer decoder 4 lớp | đối chứng: chỉ khác decoder so với baseline |

## Cấu trúc

```
notebooks/
  01_eda.ipynb              # local: khám phá dữ liệu
  02_prepare_data.ipynb     # chạy 1 lần: tải UIT-ViIC + KTVIC, gộp, tiền xử lý -> data/merged_clean(.zip)
  03_train_colab.ipynb      # Colab: train + chấm test + bảng so sánh, chỉ gọi script bên dưới
model/
  tokenizer.py              # Vocab dùng chung (tách âm tiết, <pad>=0 <bos>=1 <eos>=2 <unk>=3)
  encoders.py               # encoder ảnh pretrained (ResNet / CLIP) + transform ảnh
  embedding.py              # token + positional embedding cho Transformer decoder
  cnn_lstm.py               # CNNLSTMCaptioner
  vit_transformer.py        # ViTTransformerCaptioner
  factory.py                # build_captioner(arch) / load_captioner(ckpt): chọn mô hình theo tên
training/
  data.py                   # CocoCaptions (1 ảnh + ~5 caption), collate, vocab
  train.py                  # 1 script train / resume / eval cho mọi mô hình
evaluation/
  metrics.py                # BLEU-1/4, CIDEr (theo âm tiết) + evaluate()
  compare.py                # gom metrics_*.json của các run thành bảng markdown
inference/
  caption.py                # CaptionModel.caption() -> JSON (interface T01), dùng cho mọi checkpoint
  postprocess.py            # chuẩn câu, lọc từ cấm, cờ tin cậy thấp
docs/                       # kế hoạch từng thành viên
data/  checkpoints/          # dữ liệu, checkpoint + kết quả train (không đưa lên git)
```

Mọi lệnh chạy **từ thư mục gốc repo** dưới dạng `python -m <package>.<module>`.

## Pipeline

```
02_prepare_data ──► data/merged_clean/ ──► model.tokenizer ──► vocab.json (chung)
                                                 │
            ┌────────────────────────────────────┼─────────────────────────────────┐
  training.train --arch cnn_lstm       training.train --arch vit_trf     training.train --arch vit_trf --encoder resnet101
            └──────────────► checkpoints/<tên>/best.pt (chọn theo CIDEr val) ◄────────────┘
                                                 │
                 training.train --eval_only --split test --beam 3  ──► metrics_test_beam3.json, pred_test_beam3.json
                                                 │
                         evaluation.compare checkpoints/ ──► bảng so sánh      inference.caption ──► JSON cho API
```

### 1. Chuẩn bị dữ liệu (1 lần)

```bash
pip install -r requirements-infer.txt
# chạy notebooks/02_prepare_data.ipynb -> data/merged_clean/ và data/merged_clean.zip
python -m model.tokenizer          # -> data/merged_clean/vocab.json, cả nhóm dùng chung file này
```

Đưa `merged_clean.zip` và `vocab.json` lên `MyDrive/vietcaption/` để dùng trên Colab.

### 2. Huấn luyện

Trên Colab: mở `notebooks/03_train_colab.ipynb`, chạy phần 0 rồi phần của mô hình cần train. Trên máy có GPU:

```bash
python -m training.train --arch cnn_lstm --data_dir data/merged_clean --out_dir checkpoints/cnn_lstm --epochs 15
python -m training.train --arch vit_trf  --data_dir data/merged_clean --out_dir checkpoints/vit_s1   --epochs 15
python -m training.train --data_dir data/merged_clean --out_dir checkpoints/vit_s2 --init checkpoints/vit_s1/best.pt \
    --unfreeze_last 4 --epochs 5 --lr 1e-4 --enc_lr 1e-5 --warmup 200
python -m training.train --arch vit_trf --encoder resnet101 --data_dir data/merged_clean --out_dir checkpoints/cnn_trf --epochs 15
```

- Chạy thử trước: thêm `--limit 64 --epochs 1`.
- Bị ngắt giữa chừng: chạy lại đúng lệnh, thêm `--resume checkpoints/<tên>/last.pt`.
- Mỗi epoch chấm BLEU/CIDEr trên **val** (greedy), ghi `log.jsonl`; `best.pt` là checkpoint có CIDEr val cao nhất.
- Khi có `--init` / `--resume`, kiến trúc được đọc từ checkpoint, không cần `--arch`.

### 3. Chấm test và so sánh

Checkpoint CNN + LSTM do B train theo định dạng riêng (không kèm vocab, tên khoá khác) cần chuyển về định dạng chung trước:

```bash
python -m model.convert_cnn_lstm best_model_cnn_lstm.zip --data_dir data/merged_clean --out checkpoints/cnn_lstm/best.pt
```

Vocab của B (1191 token) được dựng lại từ train, khác `vocab.json` chung (1426) nhưng điểm vẫn so sánh được vì chấm trên câu đã giải mã.

```bash
for r in cnn_lstm vit_s2 cnn_trf; do
  python -m training.train --data_dir data/merged_clean --out_dir checkpoints/$r --init checkpoints/$r/best.pt \
      --eval_only --split test --beam 3
done
python -m evaluation.compare checkpoints/ --out checkpoints/compare_test.md
```

Điểm trong repo chấm **theo âm tiết, bỏ dấu câu**, dùng để chọn checkpoint và so sánh nội bộ. Số liệu chính thức lấy từ script chấm của A. Tập test chỉ chấm **một lần** sau khi đã chốt tham số trên val.

### 4. Inference

```bash
python -m inference.caption --ckpt checkpoints/vit_s2/best.pt anh.jpg
python -m inference.caption --ckpt checkpoints/cnn_lstm/best.pt thu_muc_anh/ --mode detailed --n 3 --out ket_qua.json
```

```python
from inference.caption import CaptionModel
m = CaptionModel("checkpoints/vit_s2/best.pt")
m.caption(PIL.Image.open("anh.jpg"), length_mode="short", num_candidates=1)
# {"request_id", "model_version", "captions": [{"rank", "text", "confidence"}], "low_confidence", "latency_ms"}
```

## Thêm mô hình mới

1. Viết class trong `model/` có cùng interface: `forward(pixel_values, ids, img_index)`, `greedy()`, `beam_search()`, `set_trainable_encoder()`, `save()` / `load()`, thuộc tính `config["encoder_name"]`, và `save()` ghi `"arch"`.
2. Đăng ký trong `model/factory.py` (`ARCHS`, `DEFAULT_ENCODER`, `model_version`) và thêm nhánh tạo mô hình trong `training/train.py` (`new_model`).

Train, chấm điểm, so sánh và `caption()` sẽ dùng được ngay.
