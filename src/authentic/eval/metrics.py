"""Detection metrics.

Convention: label 1 = AI, 0 = human; scores are "higher = more likely AI".

The headline metric is TPR at a fixed FPR, with the threshold set on human texts. This matches how a
detector is deployed (we choose the tolerable false-accusation rate first) and is the metric RAID and
the Binoculars/Pangram papers report. AUROC is reported alongside but hides behaviour in the low-FPR tail.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

DEFAULT_FPRS: tuple[float, ...] = (0.01, 0.001)


def _as_arrays(y, s) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    if y.shape != s.shape:
        raise ValueError(f"shape mismatch: {y.shape} vs {s.shape}")
    return y, s


def auroc(y, s) -> float:
    y, s = _as_arrays(y, s)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def threshold_at_fpr(neg_scores, fpr: float) -> float:
    """Smallest threshold t such that the fraction of negatives with score > t is <= fpr.

    Returns NaN when there are too few negatives to resolve this FPR (need at least 1/fpr).
    """
    neg = np.sort(np.asarray(neg_scores, dtype=float))
    n = len(neg)
    if n == 0 or n < 1.0 / fpr:
        return float("nan")
    k = int(np.floor(fpr * n))  # number of negatives allowed strictly above t
    return float(neg[n - k - 1])


def rate_above(scores, threshold: float) -> float:
    scores = np.asarray(scores, dtype=float)
    if len(scores) == 0 or np.isnan(threshold):
        return float("nan")
    return float(np.mean(scores > threshold))


def tpr_at_fpr(y, s, fpr: float) -> float:
    y, s = _as_arrays(y, s)
    t = threshold_at_fpr(s[y == 0], fpr)
    return rate_above(s[y == 1], t)


def regression(y, p) -> dict[str, float]:
    """MAE, R^2 and rank correlation of predictions against a continuous target."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if y.shape != p.shape:
        raise ValueError(f"shape mismatch: {y.shape} vs {p.shape}")
    if len(y) == 0:
        return {"mae": float("nan"), "r2": float("nan"), "spearman": float("nan")}
    out = {
        "mae": float(np.abs(p - y).mean()),
        "r2": float("nan"),
        "spearman": float("nan"),
    }
    if np.ptp(y) > 0:
        out["r2"] = float(1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        if np.ptp(p) > 0:
            out["spearman"] = float(spearmanr(y, p).statistic)
    return out


def ece(y, p, n_bins: int = 15) -> float:
    """Expected calibration error of P(AI) against binary labels (equal-width bins)."""
    y, p = _as_arrays(y, p)
    if len(y) == 0:
        return float("nan")
    bins = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def bootstrap_ci(
    metric: Callable[[np.ndarray, np.ndarray], float],
    y,
    s,
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Stratified bootstrap CI (resamples positives and negatives separately)."""
    y, s = _as_arrays(y, s)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        v = metric(y[idx], s[idx])
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def summarize(
    y, s, fprs: Sequence[float] = DEFAULT_FPRS, ci: bool = False
) -> dict[str, float]:
    """Threshold-free summary for one (test set, detector) pair."""
    y, s = _as_arrays(y, s)
    out: dict[str, float] = {
        "n_ai": int((y == 1).sum()),
        "n_human": int((y == 0).sum()),
        "auroc": auroc(y, s),
    }
    for f in fprs:
        out[f"tpr@{f:g}"] = tpr_at_fpr(y, s, f)
    if ci:
        out["auroc_lo"], out["auroc_hi"] = bootstrap_ci(auroc, y, s)
        f0 = fprs[0]
        lo, hi = bootstrap_ci(lambda a, b: tpr_at_fpr(a, b, f0), y, s)
        out[f"tpr@{f0:g}_lo"], out[f"tpr@{f0:g}_hi"] = lo, hi
    return out
