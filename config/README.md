# config/

Cấu hình của dự án, đọc bằng `retrieval/settings.py`. Sửa ở đây thay vì sửa code.

| File | Dùng cho |
| :-- | :-- |
| `app.yaml` | ứng dụng tìm ảnh: thư mục storage, mặc định API, giới hạn request, giao diện, retrieval, ảnh thu nhỏ |
| `models.yaml` | danh sách model (cổng) tìm được và tên hiển thị; thêm model mới = thêm 1 mục |
| `train/*.yaml` | bộ tham số train, chạy bằng `python -m training.train --config config/train/<tên>.yaml` |

Thứ tự ưu tiên: tham số dòng lệnh > biến môi trường `VIC_*` (ghi cạnh từng khoá trong `app.yaml`) > file YAML.

- Chạy local: sửa xong khởi động lại API (`python -m pipeline serve`).
- Docker: thư mục này được mount vào `/app/config`, sửa xong chạy `docker compose restart app`, không phải build lại.
- Giao diện web đọc `ui` + `limits` qua `GET /api/config`, nên không phải build lại web.
- Để config ở chỗ khác: `VIC_CONFIG_DIR=/đường/dẫn/config`.
