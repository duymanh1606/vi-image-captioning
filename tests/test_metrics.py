import numpy as np
import pytest

from evaluation.metrics import metric_text, score
from inference.postprocess import contains_banned, load_banned, normalize, postprocess
from model.tokenizer import Vocab
from retrieval.evaluate import rank_stats


def test_rank_stats_tie_counts_expected_rank():
    # Đáp án (cột 1) đồng điểm với cột 2, sau 1 ảnh điểm cao hơn -> hạng 2 hoặc 3 với xác suất bằng nhau
    m = rank_stats(np.array([[0.9, 0.5, 0.5]]), np.array([1]), ks=(1, 2, 3))
    assert m["R@1"] == 0 and m["R@2"] == 0.5 and m["R@3"] == 1
    assert m["MedR"] == 2.5
    assert m["MRR"] == pytest.approx((1 / 2 + 1 / 3) / 2)


def test_rank_stats_no_tie():
    m = rank_stats(np.array([[0.9, 0.1], [0.2, 0.3]]), np.array([0, 0]), ks=(1, 2))
    assert m["R@1"] == 0.5 and m["R@2"] == 1
    assert m["MRR"] == pytest.approx((1 + 1 / 2) / 2)
    assert m["MedR"] == 1.5


def test_vocab_roundtrip_and_unk():
    s = "một con chó đang chạy trên bãi cỏ."
    v = Vocab.build([s], min_freq=1)
    ids = v.encode(s)
    assert ids[0] == Vocab.BOS_ID and ids[-1] == Vocab.EOS_ID
    assert v.decode(ids) == s
    assert v.decode(v.encode("Một con mèo.")) == "một con <unk>."


def test_metric_text_drops_punctuation():
    assert metric_text("Một con chó, đang chạy.") == "một con chó đang chạy"


def test_score_identical_caption():
    pytest.importorskip("pycocoevalcap")
    m = score({1: "một con chó đang chạy trên bãi cỏ"}, {1: ["một con chó đang chạy trên bãi cỏ"]})
    assert m["BLEU-1"] == pytest.approx(1.0, abs=1e-3)


def test_postprocess_filters_banned_and_reranks():
    caps = [{"text": "con chó xxx trên cỏ", "confidence": 0.9}, {"text": "con chó <unk> trên cỏ .", "confidence": 0.2}]
    out, low = postprocess(caps, banned={"xxx"})
    assert out == [{"rank": 1, "text": "Con chó trên cỏ.", "confidence": 0.2}]
    assert low  # câu còn lại có confidence dưới ngưỡng
    assert normalize("  ") == ""


def test_banned_words_file_matches_whole_words():
    banned = load_banned()
    assert banned and not any(w.startswith("#") for w in banned)
    assert not contains_banned("Một con chó đang chạy trên bãi cỏ.", banned)
