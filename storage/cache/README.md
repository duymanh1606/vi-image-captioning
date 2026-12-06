# cache/

Dữ liệu sinh ra từ dữ liệu khác, xoá đi vẫn tạo lại được.

- `thumbs/`: ảnh thu nhỏ `<image_id>.webp` cho lưới kết quả trên giao diện, tạo từ `../datasets/merged_clean/images/` bằng
  `python -m api.thumbnails` (hoặc `python -m pipeline thumbs`, ~1 phút). API cũng tự tạo ảnh còn thiếu khi có request.
