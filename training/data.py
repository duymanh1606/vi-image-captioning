import json
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from evaluation.metrics import metric_text
from model.tokenizer import Vocab


class CocoCaptions(Dataset):

    def __init__(self, data_dir, split, vocab, transform, max_len=24, limit=0):
        # Đọc file COCO của split, gom caption theo ảnh và chuẩn bị danh sách tham chiếu để chấm điểm
        d = json.load(open(Path(data_dir) / f"captions_{split}.json", encoding="utf-8"))
        caps = defaultdict(list)
        for a in d["annotations"]:
            caps[a["image_id"]].append(a["caption"])
        self.items = [(im["id"], Path(data_dir) / "images" / im["file_name"], caps[im["id"]])
                      for im in d["images"] if caps.get(im["id"])]
        if limit:
            self.items = self.items[:limit]
        self.refs = {iid: [metric_text(c) for c in cs] for iid, _, cs in self.items}
        self.vocab, self.transform, self.max_len = vocab, transform, max_len

    def __len__(self):
        # Trả về số lượng ảnh có caption trong split
        return len(self.items)

    def __getitem__(self, i):
        # Mở ảnh, áp dụng transform và mã hoá toàn bộ caption của ảnh thứ i thành tensor ID
        iid, path, caps = self.items[i]
        img = self.transform(Image.open(path).convert("RGB"))
        ids = [torch.tensor(self.vocab.encode(c, self.max_len)) for c in caps]
        return img, ids, iid


def collate(batch, pad_id=Vocab.PAD_ID):
    # Gom batch ảnh thành tensor và trải phẳng các caption kèm chỉ số idx ánh xạ về từng ảnh
    imgs = torch.stack([b[0] for b in batch])
    seqs, idx = [], []
    for i, (_, ids, _) in enumerate(batch):
        seqs += ids
        idx += [i] * len(ids)
    return imgs, pad_sequence(seqs, batch_first=True, padding_value=pad_id), torch.tensor(idx), [b[2] for b in batch]


def load_or_build_vocab(data_dir, vocab_path=None, save_to=None):
    # Nạp vocab.json có sẵn hoặc xây mới từ tập train nếu chưa tồn tại
    vpath = Path(vocab_path or Path(data_dir) / "vocab.json")
    if vpath.exists():
        return Vocab.load(vpath)
    train = json.load(open(Path(data_dir) / "captions_train.json", encoding="utf-8"))
    vocab = Vocab.build([x["caption"] for x in train["annotations"]])
    if save_to:
        vocab.save(save_to)
        print("Chưa có vocab.json -> tạo từ train, lưu ở", save_to)
    return vocab
