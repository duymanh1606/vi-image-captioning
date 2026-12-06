# exports/

Mô hình xuất từ Colab để chạy ở máy local.

- `qwen35_2b_lora/`: adapter LoRA (r=16) của Qwen3.5-2B, train bằng `notebooks/04_finetune_colab.ipynb`
  (1.900 bước). Mô hình gốc `Qwen/Qwen3.5-2B` tự tải từ Hugging Face; `qwen_config.json` lưu prompt và kích thước ảnh lúc
  train để inference dùng đúng như vậy.

```bash
python -m inference.qwen_caption --model Qwen/Qwen3.5-2B --lora storage/models/exports/qwen35_2b_lora --load_in_4bit anh.jpg
```
