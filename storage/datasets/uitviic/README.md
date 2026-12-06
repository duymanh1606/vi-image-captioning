# uitviic/: UIT-ViIC (bộ gốc)

Bộ caption tiếng Việt cho ảnh MS-COCO chủ đề thể thao: 3.850 ảnh, mỗi ảnh ~5 caption người viết.
Tải bằng `notebooks/02_prepare_data.ipynb` (annotation từ Google Drive, ảnh từ COCO).

- `raw/UIT-ViIC/uitviic_captions_{train,val,test}2017.json`: annotation gốc dạng COCO
- `images/`: ảnh gốc tải từ COCO
- `train.jsonl` (2.695 ảnh), `uitviic_captions_val2017.jsonl` (924), `test.jsonl` (231): mỗi dòng `{"image", "captions"}`

Chỉ dùng làm đầu vào cho bước gộp; dữ liệu đã dùng để train nằm ở `../merged_clean/`.
