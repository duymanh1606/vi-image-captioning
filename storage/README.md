# storage/

Toàn bộ dữ liệu **không nằm trong git** của dự án: dataset, checkpoint, vector DB, cache. Đường dẫn mặc định khai báo ở
`retrieval/paths.py`; để thư mục này ở chỗ khác thì đặt `VIC_STORAGE=/đường/dẫn/storage`.

| Thư mục | Dùng để | Cần để chạy app? |
| :-- | :-- | :-- |
| `datasets/` | ảnh + caption: bộ gốc và bộ đã gộp, làm sạch | chỉ `merged_clean/` |
| `models/` | trọng số mô hình captioning, kết quả chấm điểm | không |
| `vector_db/` | vector caption cho tìm ảnh bằng câu tiếng Việt | có |
| `cache/` | ảnh thu nhỏ cho giao diện, sinh lại được | không (tự sinh) |

Chuyển sang máy khác: `python -m pipeline pack` (đủ chạy app) hoặc `python -m pipeline pack --full` (tất cả), chép file
`.tar` vào gốc repo ở máy mới, `tar -xf <file>.tar`, rồi `python -m pipeline`.
