# vector_db/

Vector DB cho tìm ảnh bằng câu tiếng Việt: mỗi caption trong `captions/<model>.jsonl` được nhúng bằng `BAAI/bge-m3`
(1024 chiều), mỗi mô hình captioning là một collection (`human`, `cnn_lstm`, `cnn_trf`, `vit_trf`, `qwen`).

- `vector_db.zip`: **bản gốc**, dựng trên Kaggle / Colab GPU (`retrieval.index`) rồi mang về. Có file này thì không phải
  nhúng lại (~8 phút mỗi model trên CPU).
- `qdrant/`: Qdrant local giải nén từ zip bằng `python -m retrieval.restore` (hoặc `python -m pipeline restore`).
  Sinh lại được, mỗi lần restore bản cũ đổi tên `qdrant.bak-<giờ>`. Bản Docker không dùng thư mục này mà chép vector vào
  Qdrant server (`docker compose --profile restore run --rm restore`).
- `backups/`: zip cũ (`vector_db.zip.bak-1caption`: 1 caption mỗi ảnh, trước khi có n-best), giữ để so sánh.
