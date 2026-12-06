# merged_clean/: bộ dữ liệu chung của dự án

UIT-ViIC + KTVIC đã gộp và làm sạch. **Mọi mô hình train, chấm điểm và ứng dụng tìm ảnh đều dùng bộ này.**

| Split | Ảnh | Caption | UIT-ViIC / KTVIC |
| :-- | --: | --: | :-- |
| train | 6.084 | 30.401 | 2.692 / 3.392 |
| val | 1.301 | 6.499 | 924 / 377 |
| test | 789 | 3.945 | 231 / 558 |

- `captions_{train,val,test}.json`: định dạng COCO (`images` có `id`, `file_name`, `source`; `annotations` có `image_id`, `caption`)
- `images/`: 8.174 ảnh JPEG, cạnh dài tối đa 448 px, tên `uitviic_*.jpg` / `ktvic_*.jpg`
- `preprocess_config.json`: tham số làm sạch (chuẩn hoá caption, giữ caption 4-40 âm tiết, lọc caption thiếu dấu)
- `report.json`: thống kê số caption bị sửa / loại ở mỗi split, số ảnh rò rỉ giữa các split đã xoá

Sinh bởi `notebooks/02_prepare_data.ipynb`. Trên Colab / Kaggle dùng bản nén `merged_clean.zip` (Drive `vietcaption/`).
