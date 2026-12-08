import re
import unicodedata
from pathlib import Path

LOW_CONF_THRESHOLD = 0.35
BANNED_FILE = Path(__file__).with_name("banned_words.txt")


def load_banned(path=BANNED_FILE):
    # Đọc danh sách từ cấm từ file văn bản, chuẩn hoá NFC và bỏ dòng trống/chú thích
    if not Path(path).exists():
        return set()
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return {unicodedata.normalize("NFC", l).strip().lower() for l in lines if l.strip() and not l.startswith("#")}


def normalize(text):
    # Xoá <unk>, chuẩn hoá Unicode NFC, khoảng trắng quanh dấu câu, viết hoa đầu câu và kết thúc bằng dấu chấm
    s = unicodedata.normalize("NFC", text)
    s = re.sub(r"<unk>", "", s)
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip(" .")
    return s[0].upper() + s[1:] + "." if s else ""


def contains_banned(text, banned):
    # Kiểm tra xem câu có chứa từ/cụm từ cấm nào khớp nguyên ranh giới từ hay không
    t = " " + re.sub(r"[^\w\s]", " ", text.lower()) + " "
    return any(f" {w} " in t for w in banned)


def postprocess(captions, low_conf_threshold=LOW_CONF_THRESHOLD, banned=None):
    # Chuẩn hoá, lọc bỏ caption rỗng hoặc chứa từ cấm, đánh lại rank và gắn cờ độ tin cậy thấp
    banned = load_banned() if banned is None else banned
    out = []
    for c in captions:
        text = normalize(c["text"])
        if text and not contains_banned(text, banned):
            out.append({"rank": len(out) + 1, "text": text, "confidence": round(float(c["confidence"]), 3)})
    low = not out or out[0]["confidence"] < low_conf_threshold
    return out, low
