# sources/

Checkpoint gốc nhận từ thành viên khác, giữ lại để chuyển đổi lại khi cần.

- `best_model_cnn_lstm.zip`: checkpoint CNN + LSTM (định dạng riêng của thành viên B: không kèm vocab, tên khoá khác). Chuyển sang định dạng của repo:

```bash
python -m model.convert_cnn_lstm   # -> storage/models/checkpoints/cnn_lstm/best.pt
```
