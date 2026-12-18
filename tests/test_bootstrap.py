import numpy as np

from evaluation.bootstrap import ci


def test_ci_constant_values_has_zero_width():
    assert ci(np.full(50, 1.5), n_boot=200) == {"mean": 1.5, "lo": 1.5, "hi": 1.5}


def test_ci_contains_mean_and_is_ordered():
    r = ci(np.random.default_rng(0).normal(1.0, 0.5, 500), n_boot=500)
    assert r["lo"] < r["mean"] < r["hi"]
