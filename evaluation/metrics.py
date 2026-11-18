"""Chấm điểm dùng chung cho mọi mô hình -> số liệu so sánh được với nhau.

Điểm ở đây chấm theo ÂM TIẾT, bỏ dấu câu, dùng để chọn checkpoint và so sánh nội bộ.
Con số chính thức trong báo cáo lấy từ script T06 của A (có thể chấm theo từ bằng pyvi).
"""
import re

import torch

from model.tokenizer import Vocab, tokenize


def metric_text(s):
    """Chuỗi để chấm BLEU/CIDEr: chữ thường, tách âm tiết, bỏ dấu câu."""
    return " ".join(t for t in tokenize(s) if re.match(r"\w", t))


def score(hyps, refs):
    """hyps: {image_id: câu}, refs: {image_id: [câu tham chiếu]} (đều đã qua metric_text)."""
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    gts = {i: refs[i] for i in hyps}
    res = {i: [hyps[i]] for i in hyps}
    try:
        b, _ = Bleu(4).compute_score(gts, res, verbose=0)
    except TypeError:
        b, _ = Bleu(4).compute_score(gts, res)
    c, _ = Cider().compute_score(gts, res)
    return {"BLEU-1": round(b[0], 4), "BLEU-4": round(b[3], 4), "CIDEr": round(float(c), 4)}


@torch.no_grad()
def evaluate(model, loader, vocab, device, beam=1, max_len=24, rep_penalty=1.2, amp=False):
    """Sinh caption cho mọi ảnh trong loader (CocoCaptions + collate) rồi chấm.
    model: bất kỳ captioner nào có greedy() và beam_search(). Trả (metrics, [{"image_id", "caption"}])."""
    model.eval()
    hyps, preds = {}, []
    for imgs, _, _, iids in loader:
        imgs = imgs.to(device)
        with torch.autocast("cuda", torch.float16, enabled=amp):
            if beam <= 1:
                outs = [vocab.decode(r) for r in model.greedy(imgs, Vocab.BOS_ID, Vocab.EOS_ID, max_len)]
            else:
                outs = [vocab.decode(model.beam_search(imgs[k:k + 1], Vocab.BOS_ID, Vocab.EOS_ID, beam, max_len,
                                                       rep_penalty=rep_penalty)[0][0]) for k in range(len(iids))]
        for iid, text in zip(iids, outs):
            hyps[iid] = metric_text(text)
            preds.append({"image_id": iid, "caption": text})
    return score(hyps, loader.dataset.refs), preds
