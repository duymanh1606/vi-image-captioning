# models/

Mô hình sinh caption và kết quả chấm điểm. Ứng dụng tìm ảnh **không** nạp các mô hình này (chỉ dùng caption đã sinh sẵn
trong `captions/` + vector DB); chúng cần khi train tiếp, chấm lại hoặc sinh caption cho ảnh mới.

| Thư mục | Nội dung |
| :-- | :-- |
| `checkpoints/` | trọng số 3 mô hình tự train (CNN+LSTM, ViT+Transformer, CNN+Transformer) và kết quả chấm của cả 4 mô hình |
| `exports/` | adapter LoRA của Qwen3.5-2B fine-tune trên Colab |
| `sources/` | checkpoint gốc nhận từ thành viên khác, trước khi chuyển sang định dạng của repo |
