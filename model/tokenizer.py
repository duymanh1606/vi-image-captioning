import re, json, unicodedata
from collections import Counter

def tokenize(s):
    # Chuẩn hoá Unicode NFC, viết thường rồi tách thành âm tiết và dấu câu
    return re.findall(r"\w+|[^\w\s]", unicodedata.normalize("NFC", s).lower())

class Vocab:
    PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
    PAD_ID, BOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3

    def __init__(self, itos):
        # Khởi tạo bảng ánh xạ hai chiều giữa token và ID từ danh sách itos
        self.itos = list(itos)
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    @classmethod
    def build(cls, captions, min_freq=3):
        # Xây từ điển từ tập caption, giữ các token xuất hiện từ min_freq lần trở lên
        cnt = Counter(t for c in captions for t in tokenize(c))
        words = sorted(t for t, n in cnt.items() if n >= min_freq)
        return cls([cls.PAD, cls.BOS, cls.EOS, cls.UNK] + words)

    def __len__(self):
        # Trả về tổng số token trong từ điển
        return len(self.itos)

    def encode(self, s, max_len=24):
        # Chuyển câu văn bản thành chuỗi ID, cắt theo max_len và bọc BOS/EOS
        ids = [self.stoi.get(t, self.UNK_ID) for t in tokenize(s)][:max_len - 2]
        return [self.BOS_ID] + ids + [self.EOS_ID]

    def decode(self, ids):
        # Giải mã chuỗi ID thành câu văn bản, dừng ở EOS và ghép gọn dấu câu
        out = []
        for i in ids:
            i = int(i)
            if i == self.EOS_ID:
                break
            if i not in (self.PAD_ID, self.BOS_ID):
                out.append(self.itos[i])
        return re.sub(r" ([,.;:!?])", r"\1", " ".join(out))

    def save(self, path):
        # Lưu danh sách từ vựng itos ra file JSON UTF-8
        json.dump(self.itos, open(path, "w", encoding="utf-8"), ensure_ascii=False)

    @classmethod
    def load(cls, path):
        # Nạp từ điển Vocab từ file JSON đã lưu
        return cls(json.load(open(path, encoding="utf-8")))

if __name__ == "__main__":
    from pathlib import Path

    from retrieval.paths import DATA_DIR
    train = json.load(open(Path(DATA_DIR) / "captions_train.json", encoding="utf-8"))
    vocab = Vocab.build([a["caption"] for a in train["annotations"]])
    vocab.save(Path(DATA_DIR) / "vocab.json")
    print(len(vocab), vocab.decode(vocab.encode(train["annotations"][0]["caption"])))