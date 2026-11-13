# vi-image-captioning

Fine-tune mô hình thị giác-ngôn ngữ (VLM, mặc định Qwen2-VL-2B + LoRA qua unsloth) để sinh mô tả ảnh tiếng Việt trên UIT-ViIC.

## Cấu trúc

```
config.yaml          # cấu hình: preprocess / data / model / train / eval
finetune.ipynb       # notebook chính: gọi hàm trong finetune/
eda_viic.ipynb       # khám phá dữ liệu
finetune/
  config.py          # load_config()
  download.py        # tải dataset
  text.py            # chuẩn hoá caption tiếng Việt
  preprocess.py      # làm sạch caption + ảnh -> data/uitviic_clean
  data.py            # COCO json -> Dataset hội thoại
  model.py           # load model + LoRA, lưu/tải adapter
  train.py           # SFTTrainer
  inference.py       # sinh caption
  evaluate.py        # BLEU / ROUGE-L / CIDEr
```

## Chạy

```bash
pip install -r requirements.txt
python -m finetune.download --datasets uitviic
python -m finetune.preprocess
```

Sau đó mở `finetune.ipynb` và chạy lần lượt.
