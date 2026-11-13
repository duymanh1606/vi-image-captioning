"""Fine-tune mô hình thị giác-ngôn ngữ (VLM) sinh mô tả ảnh tiếng Việt.

Các module nặng (model, train, inference) chỉ import unsloth/torch khi gọi hàm,
nên `import finetune.text` hay `finetune.data` vẫn nhẹ.
"""
