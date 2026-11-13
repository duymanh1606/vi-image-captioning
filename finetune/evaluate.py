"""Chấm điểm caption: BLEU-1..4, ROUGE-L, CIDEr (pycocoevalcap, không cần Java)."""
from .text import syllables


def _tok(s, word_segment=False):
    """Mặc định chấm theo âm tiết; word_segment=True chấm theo từ (pyvi: 'cầu_thủ bóng_chày')."""
    if word_segment:
        from pyvi import ViTokenizer
        return " ".join(t for t in ViTokenizer.tokenize(s.lower()).split() if any(c.isalnum() for c in t))
    return " ".join(syllables(s))


def score(preds, records, word_segment=False):
    """preds: {image_id: caption}; records: list từ data.load_split (chứa caption tham chiếu)."""
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge

    refs = {r["image_id"]: r["captions"] for r in records if r["image_id"] in preds}
    gts = {k: [_tok(c, word_segment) for c in v] for k, v in refs.items()}
    res = {k: [_tok(preds[k], word_segment)] for k in refs}

    out = {}
    bleu, _ = Bleu(4).compute_score(gts, res, verbose=0)
    out.update({f"BLEU-{i + 1}": b for i, b in enumerate(bleu)})
    out["ROUGE-L"], _ = Rouge().compute_score(gts, res)
    out["CIDEr"], _ = Cider().compute_score(gts, res)
    return {k: round(float(v) * 100, 2) for k, v in out.items()}
