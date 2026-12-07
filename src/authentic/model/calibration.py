"""Calibration and conformal abstention on top of a detector's scores.

- **Temperature:** one number that rescales logits so P(AI) can be read as a probability, fitted by NLL on
  validation rows. It never changes the ranking, so it doesn't change TPR at a fixed FPR.
- **Conformal bands:** "likely AI" above a threshold that at most `alpha_human` of human texts exceed, "likely
  human" below one that at most `alpha_ai` of AI texts fall under, "unsure" between. The thresholds are
  finite-sample order statistics, so the two error rates hold on average over calibration draws, for text
  exchangeable with the calibration set. They promise nothing on other kinds of text.
- **By length:** short texts score differently, so each length bucket gets its own bands, and texts shorter
  than the smallest calibrated bucket always abstain.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

AI, HUMAN, UNSURE = "likely AI", "likely human", "unsure"


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    return np.log(p) - np.log1p(-p)


def fit_temperature(y, p) -> float:
    """The T that minimizes the NLL of sigmoid(logit(p) / T)."""
    y, z = np.asarray(y, dtype=float), logit(p)

    def nll(log_t: float) -> float:
        s = z / np.exp(log_t)
        return float(np.mean(np.logaddexp(0, s) - y * s))

    return float(np.exp(minimize_scalar(nll, bounds=(-4, 4), method="bounded").x))


def apply_temperature(p, t: float) -> np.ndarray:
    return 1 / (1 + np.exp(-logit(p) / t))


def upper_threshold(scores, alpha: float) -> float:
    """t with P(new score > t) <= alpha. Infinite when there are too few scores to promise that."""
    s = np.sort(np.asarray(scores, dtype=float))
    k = int(np.ceil((len(s) + 1) * (1 - alpha) - 1e-9))
    return float(s[k - 1]) if k <= len(s) else float("inf")


def lower_threshold(scores, alpha: float) -> float:
    """t with P(new score < t) <= alpha."""
    return -upper_threshold(-np.asarray(scores, dtype=float), alpha)


@dataclass(frozen=True)
class Bands:
    ai_above: float
    human_below: float

    @classmethod
    def fit(cls, y, score, alpha_human: float = 0.01, alpha_ai: float = 0.05) -> Bands:
        y, score = np.asarray(y), np.asarray(score, dtype=float)
        hi = upper_threshold(score[y == 0], alpha_human)
        lo = lower_threshold(score[y == 1], alpha_ai)
        # When the classes separate cleanly lo lands above hi: keep both promises and leave no text in both bands.
        return cls(hi, min(lo, hi))

    def decide(self, score: float) -> str:
        if score > self.ai_above:
            return AI
        return HUMAN if score < self.human_below else UNSURE


@dataclass(frozen=True)
class LengthBands:
    min_words: tuple[int, ...]  # ascending lower edge of each bucket
    bands: tuple[Bands, ...]

    @classmethod
    def fit(cls, calib: dict[int, tuple[np.ndarray, np.ndarray]], **kw) -> LengthBands:
        """`calib` maps a bucket's lower word count to (labels, scores) of texts of that length."""
        edges = tuple(sorted(calib))
        return cls(edges, tuple(Bands.fit(*calib[e], **kw) for e in edges))

    def decide(self, score: float, n_words: int) -> str:
        i = bisect.bisect_right(self.min_words, n_words) - 1
        return UNSURE if i < 0 else self.bands[i].decide(score)
