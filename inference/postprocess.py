"""Hậu xử lý dùng chung cho cả 2 mô hình (T13): chuẩn câu (BR-05), lọc từ cấm (BR-07), cờ tin cậy thấp (BR-09).

    from inference.postprocess import postprocess
    caps, low = postprocess([{"text": "một người đang chạy xe máy .", "confidence": 0.6}])
"""
import re
import unicodedata
from pathlib import Path

LOW_CONF_THRESHOLD = 0.35          # chỉnh lại sau khi xem phân bố confidence trên val
BANNED_FILE = Path(__file__).with_name("banned_words.txt")   # mỗi dòng 1 từ/cụm từ cấm, chữ thường


def load_banned(path=BANNED_FILE):
    if not Path(path).exists():
        return set()
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return {unicodedata.normalize("NFC", l).strip().lower() for l in lines if l.strip() and not l.startswith("#")}


def normalize(text):
    s = unicodedata.normalize("NFC", text)
    s = re.sub(r"<unk>", "", s)
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip(" .")
    return s[0].upper() + s[1:] + "." if s else ""


def contains_banned(text, banned):
    t = " " + re.sub(r"[^\w\s]", " ", text.lower()) + " "
    return any(f" {w} " in t for w in banned)


def postprocess(captions, low_conf_threshold=LOW_CONF_THRESHOLD, banned=None):
    """captions: [{"text", "confidence"}] đã xếp từ tốt đến kém.
    Trả (captions đã chuẩn hoá + bỏ câu có từ cấm + đánh lại rank, low_confidence)."""
    banned = load_banned() if banned is None else banned
    out = []
    for c in captions:
        text = normalize(c["text"])
        if text and not contains_banned(text, banned):
            out.append({"rank": len(out) + 1, "text": text, "confidence": round(float(c["confidence"]), 3)})
    low = not out or out[0]["confidence"] < low_conf_threshold
    return out, low
