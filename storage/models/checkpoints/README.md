# checkpoints/

Mỗi thư mục con là một lần train (`python -m training.train --out_dir storage/models/checkpoints/<run>`) hoặc một lần chấm.

| Run | Mô hình | Có `best.pt`? |
| :-- | :-- | :-- |
| `cnn_lstm/` | CNN (ResNet-101) + LSTM attention: baseline | có |
| `vit_s1/` | ViT + Transformer giai đoạn 1 (đóng băng encoder) | chỉ log |
| `vit_s2/` | ViT + Transformer giai đoạn 2 (mở 4 lớp cuối): **mô hình chính** | có |
| `cnn_trf/` | CNN (ResNet-101) + Transformer: đối chứng, chỉ khác decoder với baseline | có |
| `cnn_trf_s2/` | CNN + Transformer giai đoạn 2 (train tiếp 5 epoch từ cnn_trf) | chỉ log |
| `qwen35_2b/` | Qwen3.5-2B + LoRA (adapter ở `../exports/`): chỉ kết quả chấm | không |
| `qwen35_2b_zeroshot/` | Qwen3.5-2B chưa fine-tune: chỉ kết quả chấm | không |

Trong mỗi run:
- `best.pt`: checkpoint tốt nhất theo CIDEr val (kiến trúc + vocab lưu kèm, nạp bằng `model.factory.load_captioner`)
- `log.jsonl`: loss / điểm val theo epoch
- `dec_val_b<beam>_rp<rep_penalty>/`, `decode_grid_val.csv`: thử tham số giải mã trên val
- `test/metrics_test_beam*.json`, `test/pred_test_beam*.json`: điểm và caption dự đoán trên test (chấm đúng 1 lần)

File chung: `best_decode_*.json` (tham số giải mã chọn trên val cho từng mô hình), `compare_test*.md` (bảng so sánh,
`python -m evaluation.compare`), `README_*.md` (ghi chú từng mô hình), `vocab.json` (từ điển chung của 3 mô hình tự train).
