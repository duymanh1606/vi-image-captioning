# vi-image-captioning

Fine-tune mô hình thị giác-ngôn ngữ (VLM, mặc định Qwen2-VL-2B + LoRA) để sinh mô tả ảnh tiếng Việt trên UIT-ViIC + KTVIC.
Train trên Kaggle, chạy inference ở local.

## Cấu trúc

```
notebooks/
  01_eda.ipynb            # local: khám phá dữ liệu
  02_prepare_data.ipynb   # local, chạy 1 lần: tải UIT-ViIC + KTVIC, gộp, tiền xử lý -> data/merged_clean(.zip)
  03_train.ipynb          # Kaggle: train, lưu adapter -> final.zip
inference/
  caption.py              # local: model gốc + adapter -> caption
checkpoints/              # adapter tải từ Kaggle về (không đưa lên git)
data/                     # dữ liệu (không đưa lên git)
requirements-infer.txt    # local
requirements-train.txt    # Kaggle
```

## Quy trình

1. **Local**: `pip install -r requirements-infer.txt`, rồi chạy `notebooks/02_prepare_data.ipynb`.
   Upload `data/merged_clean.zip` lên Kaggle thành Dataset (Private).
2. **Kaggle**: tạo notebook từ `notebooks/03_train.ipynb`, bật GPU + Internet, Add Input dataset trên.
   Train xong: **Save Version → Save & Run All**, rồi tải `final.zip` ở tab Output.
3. **Local**: giải nén vào `checkpoints/` và chạy:

```bash
python inference/caption.py anh.jpg                      # mặc định --adapter checkpoints/final
python inference/caption.py thu_muc_anh/ --out ket_qua.json
```

`caption.py` đọc `train_info.json` trong thư mục adapter để dùng đúng model gốc, prompt và kích thước ảnh như lúc train.
