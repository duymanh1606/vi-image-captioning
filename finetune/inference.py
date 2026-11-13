"""Sinh caption từ ảnh."""
from PIL import Image
from tqdm.auto import tqdm


def caption_image(model, processor, image, instruction, max_new_tokens=64, **gen_kwargs):
    """image: đường dẫn hoặc PIL.Image -> chuỗi caption."""
    from unsloth import FastVisionModel

    FastVisionModel.for_inference(model)
    if not isinstance(image, Image.Image):
        image = Image.open(image).convert("RGB")
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": instruction}]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(image, prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
    gen_kwargs.setdefault("do_sample", False)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, use_cache=True, **gen_kwargs)
    return processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


def caption_records(model, processor, records, instruction, limit=None, **kw):
    """Sinh caption cho list record (từ data.load_split) -> {image_id: caption}."""
    records = records[:limit] if limit else records
    return {r["image_id"]: caption_image(model, processor, r["image_path"], instruction, **kw)
            for r in tqdm(records, desc="caption")}
