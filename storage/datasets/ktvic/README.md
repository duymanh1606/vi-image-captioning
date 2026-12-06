# ktvic/: KTVIC (bộ gốc)

Bộ caption tiếng Việt cho ảnh đời sống hằng ngày ở Việt Nam: 4.327 ảnh, mỗi ảnh ~5 caption người viết.
Annotation từ github.com/pacman-ctm/ktvic, ảnh từ Google Drive ghi trong README của repo đó. Tải bằng
`notebooks/02_prepare_data.ipynb`.

- `raw/train_data.json`, `raw/test_data.json`: annotation gốc
- `raw/train-images.zip`, `raw/public-test-images.zip`: zip ảnh tải về (đã giải nén vào `images/`, giữ lại để khỏi tải lại)
- `images/train-images/` (3.769 ảnh), `images/public-test-images/` (558 ảnh)

KTVIC không có tập val: bước gộp tách 10% ảnh train làm val. Chỉ dùng làm đầu vào cho bước gộp; dữ liệu đã dùng để
train nằm ở `../merged_clean/`.
