"""Chạy / chấm Qwen3.5 (đã fine-tune LoRA bằng notebooks/04_finetune_colab.ipynb) trên máy local, chỉ cần transformers.

Model gốc + adapter LoRA tải từ Drive (runs/qwen35_2b/lora/), quantize 4-bit lúc nạp (~1.9 GB VRAM với 2B):
    python -m inference.qwen_caption --model Qwen/Qwen3.5-2B --lora storage/models/exports/qwen35_2b_lora --load_in_4bit \\
        --split test --out_dir storage/models/checkpoints/qwen35_2b/test --version qwen35-2b-lora
    python -m inference.qwen_caption --model Qwen/Qwen3.5-2B --lora storage/models/exports/qwen35_2b_lora --load_in_4bit anh.jpg

Zero-shot (model gốc, chưa fine-tune):
    python -m inference.qwen_caption --model Qwen/Qwen3.5-2B --load_in_4bit --split test \\
        --out_dir storage/models/checkpoints/qwen35_2b_zeroshot/test --version qwen35-2b-zeroshot

Prompt / kích thước ảnh lấy từ qwen_config.json mà notebook lưu cùng adapter (giống hệt lúc train). Sinh caption greedy,
chỉ giữ câu đầu, chấm bằng evaluation.metrics -> điểm so sánh được với 3 mô hình còn lại (evaluation.compare).
"""
import argparse
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image

from retrieval import paths

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULTS = {"prompt": "Mô tả bức ảnh bằng một câu tiếng Việt.", "img_size": 448}
SKIP_QUANT = ["visual", "lm_head"]       # giữ vision encoder + lm_head ở 16-bit, chỉ quantize language model


def load_split(data_dir, split):
    d = json.load(open(Path(data_dir) / f"captions_{split}.json", encoding="utf-8"))
    caps = defaultdict(list)
    for a in d["annotations"]:
        caps[a["image_id"]].append(a["caption"])
    return [(im["id"], str(Path(data_dir) / "images" / im["file_name"]), caps[im["id"]])
            for im in d["images"] if caps[im["id"]]]


def clean(text):
    """Bỏ khối <think>, chỉ giữ câu đầu tiên (giống notebook 04)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    first = re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0]
    return first.strip() or text


def bnb_config():
    from transformers import BitsAndBytesConfig
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=torch.float16, llm_int8_skip_modules=SKIP_QUANT)


class QwenCaptioner:
    def __init__(self, model, lora=None, load_in_4bit=False, prompt=None, img_size=None, device="cuda"):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        cfg = dict(DEFAULTS)
        for d in [model, lora]:                       # qwen_config.json lưu cùng adapter / bản xuất (prompt lúc train)
            if d and (Path(d) / "qwen_config.json").exists():
                cfg.update(json.load(open(Path(d) / "qwen_config.json", encoding="utf-8")))
        self.prompt = prompt or cfg["prompt"]
        self.img_size = img_size or cfg["img_size"]
        self.processor = AutoProcessor.from_pretrained(lora or model)
        kw = {"quantization_config": bnb_config()} if load_in_4bit else {}
        self.model = AutoModelForImageTextToText.from_pretrained(model, dtype=torch.float16, device_map=device,
                                                                 low_cpu_mem_usage=True, **kw)
        if lora:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, lora)
        self.model.eval()
        self.device = device

    def load_image(self, path):
        img = Image.open(path).convert("RGB")
        img.thumbnail((self.img_size, self.img_size))
        return img

    @torch.no_grad()
    def raw(self, path, max_new_tokens=40):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.prompt}]}]
        text = self.processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                                  enable_thinking=False)
        inputs = self.processor(images=[self.load_image(path)], text=[text], return_tensors="pt").to(self.device)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
        return self.processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    def caption(self, path):
        return clean(self.raw(path))


def evaluate_split(cap, data_dir, split, out_dir, version, limit=0, model_name=""):
    from evaluation.metrics import metric_text, score
    items = load_split(data_dir, split)[:limit or None]
    preds, n_think, t0 = [], 0, time.time()
    for k, (iid, path, _) in enumerate(items):
        r = cap.raw(path)
        n_think += "<think>" in r
        preds.append({"image_id": iid, "caption": clean(r)})
        if k % 50 == 0:
            print(f"{k}/{len(items)} ({time.time() - t0:.0f}s) {preds[-1]['caption']!r}", flush=True)
    m = score({p["image_id"]: metric_text(p["caption"]) for p in preds},
              {iid: [metric_text(c) for c in cs] for iid, _, cs in items})
    os.makedirs(out_dir, exist_ok=True)
    json.dump(preds, open(f"{out_dir}/pred_{split}_beam1.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    info = {"model_version": version, "arch": "qwen3.5-vlm", "encoder": model_name, "split": split, "beam": 1,
            "prompt": cap.prompt, "img_size": cap.img_size, "n_images": len(items),
            "sec_per_image": round((time.time() - t0) / max(1, len(items)), 3),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
    json.dump({**info, **m}, open(f"{out_dir}/metrics_{split}_beam1.json", "w"), indent=2)
    print(f"{split}: {m} | {n_think} câu có <think> | {info['sec_per_image']}s/ảnh | VRAM {info['peak_vram_gb']} GB"
          f" -> {out_dir}")
    return m


def iter_images(paths):
    for p in map(Path, paths):
        if p.is_dir():
            yield from sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        else:
            yield p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="*", help="file ảnh hoặc thư mục ảnh (bỏ trống nếu dùng --split)")
    ap.add_argument("--model", required=True, help="thư mục xuất từ notebook 04, hoặc id HF (vd Qwen/Qwen3.5-2B)")
    ap.add_argument("--lora", help="thư mục adapter LoRA (khi --model là model gốc)")
    ap.add_argument("--load_in_4bit", action="store_true", help="quantize lúc nạp (không cần với bản đã xuất 4-bit)")
    ap.add_argument("--prompt", help="mặc định: lấy từ qwen_config.json của bản xuất")
    ap.add_argument("--img_size", type=int)
    ap.add_argument("--data_dir", default=paths.DATA_DIR)
    ap.add_argument("--split", help="val / test: sinh caption cho cả split rồi chấm")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out_dir", help="mặc định storage/models/checkpoints/qwen_local/<split>")
    ap.add_argument("--version", default="qwen35-2b-lora-4bit-local", help="tên hiện trong bảng so sánh")
    a = ap.parse_args()

    cap = QwenCaptioner(a.model, a.lora, a.load_in_4bit, a.prompt, a.img_size)
    print(f"nạp {a.model}{' + ' + a.lora if a.lora else ''} | VRAM {torch.cuda.memory_allocated() / 2 ** 30:.2f} GB"
          f" | prompt {cap.prompt!r} | img_size {cap.img_size}")
    if a.split:
        evaluate_split(cap, a.data_dir, a.split, a.out_dir or f"{paths.CHECKPOINTS}/qwen_local/{a.split}", a.version,
                       a.limit, a.model)
    for p in iter_images(a.images):
        print(p, "->", cap.caption(p))


if __name__ == "__main__":
    main()
