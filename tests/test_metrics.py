import numpy as np
import pytest

from authentic.eval import metrics as M


def test_auroc_perfect_and_random():
    y = np.array([0, 0, 1, 1])
    assert M.auroc(y, [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert M.auroc(y, [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert np.isnan(M.auroc([1, 1], [0.1, 0.2]))


def test_threshold_at_fpr_exact():
    neg = np.arange(1000, dtype=float)  # 0..999
    t = M.threshold_at_fpr(neg, 0.01)
    # exactly 10 negatives (990..999) must lie strictly above t
    assert (neg > t).sum() == 10
    assert M.rate_above(neg, t) == pytest.approx(0.01)


def test_threshold_requires_enough_negatives():
    assert np.isnan(M.threshold_at_fpr(np.arange(50), 0.01))
    assert not np.isnan(M.threshold_at_fpr(np.arange(100), 0.01))


def test_tpr_at_fpr():
    rng = np.random.default_rng(0)
    neg = rng.normal(0, 1, 5000)
    pos = rng.normal(3, 1, 5000)
    y = np.r_[np.zeros_like(neg), np.ones_like(pos)]
    s = np.r_[neg, pos]
    # For N(3,1) vs N(0,1), TPR at 1% FPR = P(Z > 2.326 - 3) ~= 0.75
    assert M.tpr_at_fpr(y, s, 0.01) == pytest.approx(0.75, abs=0.03)


def test_ties_do_not_inflate_tpr():
    # All scores equal: no threshold separates them, so TPR at 1% FPR must be 0.
    y = np.r_[np.zeros(200), np.ones(200)]
    s = np.zeros(400)
    assert M.tpr_at_fpr(y, s, 0.01) == 0.0


def test_ece():
    y = np.array([0, 1] * 50)
    assert M.ece(y, np.full(100, 0.5)) == pytest.approx(0.0)
    assert M.ece(y, np.where(y == 1, 1.0, 0.0)) == pytest.approx(0.0)
    assert M.ece(y, np.full(100, 0.9)) == pytest.approx(0.4)


def test_summarize_keys_and_ci():
    rng = np.random.default_rng(1)
    y = np.r_[np.zeros(1000), np.ones(500)]
    s = np.r_[rng.normal(0, 1, 1000), rng.normal(2, 1, 500)]
    out = M.summarize(y, s, ci=True)
    assert out["n_ai"] == 500 and out["n_human"] == 1000
    assert out["auroc_lo"] <= out["auroc"] <= out["auroc_hi"]
    assert out["tpr@0.01_lo"] <= out["tpr@0.01"] <= out["tpr@0.01_hi"]
    assert not np.isnan(out["tpr@0.001"])
