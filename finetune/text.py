"""Xử lý văn bản tiếng Việt cho caption."""
import re
import unicodedata

TONES = ["̀", "́", "̉", "̃", "̣"]  # huyền, sắc, hỏi, ngã, nặng
PAIRS = ["oa", "oe", "uy"]


def _build_tone_map():
    """Kiểu bỏ dấu mới (hoà, thuỷ) -> kiểu cũ phổ biến (hòa, thủy), chỉ với vần mở."""
    m = {}
    for v1, v2 in PAIRS:
        for t in TONES:
            for a, b in [(v1, v2), (v1.upper(), v2), (v1.upper(), v2.upper())]:
                new = a + unicodedata.normalize("NFC", b + t)
                old = unicodedata.normalize("NFC", a + t) + b
                m[new] = old
    return m


TONE_MAP = _build_tone_map()
TONE_RE = re.compile("(" + "|".join(map(re.escape, TONE_MAP)) + r")(?![^\W\d_])")
VI_CHARS = set("àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ")


def normalize_caption(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    s = TONE_RE.sub(lambda m: TONE_MAP[m.group(1)], s)
    s = re.sub(r"[​﻿\t\r\n]", " ", s)
    s = re.sub(r'\s+([,.;:!?)"])', r"\1", s)          # bỏ khoảng trắng trước dấu câu
    s = re.sub(r"([,;:!?])(?=[^\s\d])", r"\1 ", s)     # thêm khoảng trắng sau dấu câu
    s = re.sub(r"\s+", " ", s).strip()
    s = s.strip(" .")
    if s:
        s = s[0].upper() + s[1:] + "."
    return s


def syllables(s: str):
    return re.findall(r"[^\W_]+", s.lower())


def accent_ratio(s: str) -> float:
    """Tỉ lệ âm tiết có dấu tiếng Việt; thấp bất thường => caption có thể bị gõ không dấu."""
    syl = syllables(s)
    if not syl:
        return 0.0
    return sum(any(c in VI_CHARS for c in w) for w in syl) / len(syl)
