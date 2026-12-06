# datasets/

Dữ liệu ảnh + caption tiếng Việt.

| Thư mục | Nội dung | Sinh bởi |
| :-- | :-- | :-- |
| `uitviic/` | UIT-ViIC gốc (ảnh COCO chủ đề thể thao) | `notebooks/02_prepare_data.ipynb` bước 1 |
| `ktvic/` | KTVIC gốc (ảnh đời sống Việt Nam) | `notebooks/02_prepare_data.ipynb` bước 1 |
| `merged_clean/` | 2 bộ trên gộp + làm sạch, chia train / val / test: **dữ liệu dùng cho mọi bước sau** | `notebooks/02_prepare_data.ipynb` bước 2-3 |

`uitviic/` và `ktvic/` chỉ cần khi chạy lại tiền xử lý. Train, chấm điểm và ứng dụng tìm ảnh chỉ đọc `merged_clean/`.
