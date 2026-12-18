"""Khoảng tin cậy 95% bootstrap cho CIDEr test từ captions/pred_test -> results/captioning/bootstrap_test.json."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from retrieval.paths import DATA_DIR

MODELS = ["qwen", "vit_trf", "cnn_trf", "cnn_lstm"]


def per_image_cider(hyps, refs):
    from pycocoevalcap.cider.cider import Cider
    ids = sorted(hyps)
    _, scores = Cider().compute_score({i: refs[i] for i in ids}, {i: [hyps[i]] for i in ids})
    return ids, np.asarray(scores, dtype=float)


def ci(values, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (n_boot, len(values)))].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": round(float(values.mean()), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}


def main():
    from evaluation.metrics import metric_text
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", default="captions/pred_test")
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--out", default="results/captioning/bootstrap_test.json")
    a = ap.parse_args()
    test = json.load(open(Path(DATA_DIR) / "captions_test.json", encoding="utf-8"))
    refs = {}
    for ann in test["annotations"]:
        refs.setdefault(ann["image_id"], []).append(metric_text(ann["caption"]))
    scores = {}
    for m in a.models:
        rows = [json.loads(l) for l in open(Path(a.pred_dir) / f"{m}.jsonl", encoding="utf-8")]
        ids, s = per_image_cider({r["image_id"]: metric_text(r["caption"]) for r in rows}, refs)
        scores[m] = dict(zip(ids, s))
    ids = sorted(set.intersection(*(set(v) for v in scores.values())))
    vec = {m: np.array([scores[m][i] for i in ids]) for m in a.models}
    out = {"n_images": len(ids), "n_boot": a.n_boot,
           "models": {m: ci(v, a.n_boot) for m, v in vec.items()},
           "diffs": {f"{x} - {y}": ci(vec[x] - vec[y], a.n_boot) for x, y in combinations(a.models, 2)}}
    Path(a.out).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for k, v in {**out["models"], **out["diffs"]}.items():
        print(f"{k:22} {v['mean']:.3f}  [{v['lo']:.3f}, {v['hi']:.3f}]")


if __name__ == "__main__":
    main()
