"""Sinh mô tả ảnh tiếng Việt bằng adapter LoRA đã train trên Kaggle.

    python inference/caption.py anh.jpg
    python inference/caption.py anh1.jpg anh2.png thu_muc_anh/ --adapter checkpoints/final
    python inference/caption.py thu_muc_anh/ --out ket_qua.json

Thư mục --adapter (giải nén từ final.zip) gồm adapter LoRA + processor + train_info.json
(base_model, instruction, max_side). Nếu là model đã gộp (merged) thì load thẳng, không cần model gốc.
"""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load(adapter_dir, base_model=None, load_in_4bit=True):
    """Trả (model, processor, train_info)."""
    adapter_dir = Path(adapter_dir)
    info_path = adapter_dir / "train_info.json"
    info = json.load(open(info_path, encoding="utf-8")) if info_path.exists() else {}
    is_adapter = (adapter_dir / "adapter_config.json").exists()
    cuda = torch.cuda.is_available()

    if is_adapter:
        base = base_model or info.get("base_model")
        if not base:
            raise SystemExit("Không biết model gốc: thiếu train_info.json, hãy truyền --base")
    else:
        base = str(adapter_dir)  # model đã gộp

    kw = {"dtype": torch.float16 if cuda else torch.float32}
    if not cuda and "bnb-4bit" in base:
        # bitsandbytes 4-bit cần CUDA -> dùng bản đầy đủ của cùng model
        base = base.replace("-bnb-4bit", "")
        print(f"! Không có CUDA, dùng model gốc không lượng tử hoá: {base} (chậm, tốn RAM)")
    elif cuda and load_in_4bit and "bnb-4bit" not in base:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)

    model = AutoModelForImageTextToText.from_pretrained(base, device_map="auto" if cuda else None, **kw)
    if is_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()

    try:
        processor = AutoProcessor.from_pretrained(str(adapter_dir))
    except Exception:
        processor = AutoProcessor.from_pretrained(base)
    return model, processor, info


@torch.inference_mode()
def caption(model, processor, image, instruction, max_side=448, max_new_tokens=64):
    """image: đường dẫn hoặc PIL.Image -> chuỗi caption."""
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    image = image.convert("RGB")
    if max_side:
        image.thumbnail((max_side, max_side))  # giống tiền xử lý lúc train
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": instruction}]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(images=[image], text=[prompt], return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


def collect_images(paths):
    for p in map(Path, paths):
        if p.is_dir():
            yield from sorted(f for f in p.rglob("*") if f.suffix.lower() in IMAGE_EXTS)
        else:
            yield p


def main():
    ap = argparse.ArgumentParser(description="Sinh mô tả ảnh tiếng Việt")
    ap.add_argument("images", nargs="+", help="file ảnh hoặc thư mục ảnh")
    ap.add_argument("--adapter", default="checkpoints/final", help="thư mục giải nén từ final.zip")
    ap.add_argument("--base", help="ghi đè model gốc trong train_info.json")
    ap.add_argument("--instruction", help="ghi đè prompt trong train_info.json")
    ap.add_argument("--max_side", type=int, help="ghi đè max_side trong train_info.json (0 = giữ nguyên)")
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--no_4bit", action="store_true", help="không lượng tử hoá 4-bit (tốn VRAM hơn)")
    ap.add_argument("--out", help="lưu kết quả ra file json")
    args = ap.parse_args()

    model, processor, info = load(args.adapter, args.base, not args.no_4bit)
    instruction = args.instruction or info.get("instruction", "Mô tả bức ảnh này bằng một câu tiếng Việt.")
    max_side = args.max_side if args.max_side is not None else info.get("max_side", 448)

    results = {}
    for p in collect_images(args.images):
        results[str(p)] = caption(model, processor, p, instruction, max_side, args.max_new_tokens)
        print(f"{p}\t{results[str(p)]}", flush=True)

    if args.out:
        json.dump(results, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("->", args.out)


if __name__ == "__main__":
    main()
