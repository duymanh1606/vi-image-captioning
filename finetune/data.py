"""Đọc dữ liệu COCO đã làm sạch -> Dataset hội thoại cho VLM (định dạng unsloth/TRL)."""
import json
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image


def load_split(data_dir, split):
    """Trả list record {image_id, image_path, captions} của một split ('train'/'val'/'test')."""
    data_dir = Path(data_dir)
    files = [p for p in data_dir.glob("*.json") if split in p.name.lower() and "report" not in p.name]
    if len(files) != 1:
        raise FileNotFoundError(f"Cần đúng 1 file json chứa '{split}' trong {data_dir}, thấy {files}")
    d = json.load(open(files[0], encoding="utf-8"))
    caps = defaultdict(list)
    for a in d["annotations"]:
        caps[a["image_id"]].append(a["caption"])
    return [
        {"image_id": im["id"], "image_path": str(data_dir / "images" / im["file_name"]), "captions": caps[im["id"]]}
        for im in d["images"] if caps[im["id"]]
    ]


def to_messages(image, instruction, caption=None):
    """Một mẫu hội thoại: user = ảnh + lệnh, assistant = caption (bỏ trống khi suy luận)."""
    msgs = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": instruction}]}]
    if caption is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": caption}]})
    return {"messages": msgs}


class CaptionDataset:
    """Dataset lười: chỉ mở ảnh khi lấy mẫu, nên không tốn RAM.

    mode='all'   : mỗi (ảnh, caption) là một mẫu  (~5 mẫu/ảnh)
    mode='random': mỗi ảnh một mẫu, caption chọn ngẫu nhiên mỗi lần lấy
    """

    def __init__(self, records, instruction, mode="all", seed=42):
        self.records, self.instruction, self.mode = records, instruction, mode
        self.rng = random.Random(seed)
        if mode == "all":
            self.index = [(i, j) for i, r in enumerate(records) for j in range(len(r["captions"]))]
        elif mode == "random":
            self.index = [(i, None) for i in range(len(records))]
        else:
            raise ValueError("mode phải là 'all' hoặc 'random'")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        i, j = self.index[k]
        r = self.records[i]
        cap = r["captions"][j] if j is not None else self.rng.choice(r["captions"])
        img = Image.open(r["image_path"]).convert("RGB")
        return to_messages(img, self.instruction, cap)


def build_datasets(data_dir, instruction, train_mode="all", seed=42, **_):
    """Tiện cho notebook: trả (train_ds, val_ds, test_records)."""
    train = CaptionDataset(load_split(data_dir, "train"), instruction, train_mode, seed)
    val = CaptionDataset(load_split(data_dir, "val"), instruction, "random", seed)
    test = load_split(data_dir, "test")
    return train, val, test
