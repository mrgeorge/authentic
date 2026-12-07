"""Rules shared by every backend: verdict, uncertainty cue, and word classes -> spans.

Under `MIN_WORDS` words, or for empty text, the verdict is `not_enough_signal` and no scores are shown.

With calibrated bands (`authentic.server.calibration`), on the temperature-scaled P(AI) of the text's length
bucket (`band_verdict`):

- below `human_below`: `human`;
- between the edges: `unsure`;
- above `ai_above`: `ai` when involvement is at least `mixed_involvement`, else `mixed` (flagged, but the model
  thinks a person wrote much of it).

Without bands, one operating-point threshold `t` (1% FPR on validation; `verdict`): `human` at or below it, `ai`
or `mixed` above it the same way, and no `unsure`.

`mixed_involvement` (default 0.5) is a product choice, not fitted: an open UX question.

Strength is how far P(AI) sits past the edge it crossed, in logits (< 1 weak, < 2.5 moderate, else strong): an
uncertainty cue for the badge, not a probability. `unsure` has none.
"""

from __future__ import annotations

import math
import re

import numpy as np

from authentic.server.schema import MIN_WORDS, Span

CLASSES = ("human", "ai_assisted", "ai_generated")
WORD = re.compile(r"\S+")
MIXED_INVOLVEMENT = 0.5


def word_offsets(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in WORD.finditer(text)]


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p) - math.log1p(-p)


def strength(p_ai: float, threshold: float) -> str:
    d = abs(_logit(p_ai) - _logit(threshold))
    return "weak" if d < 1 else "moderate" if d < 2.5 else "strong"


def verdict(
    p_ai: float,
    involvement: float,
    threshold: float,
    mixed_involvement: float = MIXED_INVOLVEMENT,
) -> str:
    if p_ai <= threshold:
        return "human"
    return "ai" if involvement >= mixed_involvement else "mixed"


def band_verdict(
    band: str, involvement: float, mixed_involvement: float = MIXED_INVOLVEMENT
) -> str:
    """The verdict for a calibrated band ("ai", "human" or "unsure")."""
    if band == "ai":
        return "ai" if involvement >= mixed_involvement else "mixed"
    return band


def enough_signal(n_words: int) -> bool:
    return n_words >= MIN_WORDS


def _runs(labels: list[int]) -> list[list[int]]:
    """[label, first, last+1] for each maximal run of equal labels."""
    runs: list[list[int]] = []
    for i, lab in enumerate(labels):
        if runs and runs[-1][0] == lab:
            runs[-1][2] = i + 1
        else:
            runs.append([lab, i, i + 1])
    return runs


def smooth(labels: list[int], min_run: int) -> list[int]:
    """Fold runs shorter than `min_run` words into their longer neighbour, shortest first, so highlights come
    out as phrases and sentences rather than confetti. A text with a single run is left alone."""
    labels = list(labels)
    while True:
        runs = _runs(labels)
        short = [r for r in runs if r[2] - r[1] < min_run]
        if len(runs) < 2 or not short:
            return labels
        lab, a, b = min(short, key=lambda r: (r[2] - r[1], r[1]))
        k = runs.index([lab, a, b])
        neighbours = [runs[j] for j in (k - 1, k + 1) if 0 <= j < len(runs)]
        target = max(neighbours, key=lambda r: r[2] - r[1])[0]
        labels[a:b] = [target] * (b - a)


def spans_from_word_probs(
    words: list[tuple[int, int]], probs: np.ndarray, min_run: int = 3
) -> list[Span]:
    """Spans from per-word class probabilities (n_words x 3, rows may be NaN for unscored words).

    Each word takes its most likely class; an unscored word takes its nearest scored neighbour's probabilities.
    """
    probs = np.asarray(probs, dtype=np.float64).reshape(len(words), len(CLASSES))
    ok = ~np.isnan(probs).any(axis=1)
    if not ok.any():
        return []
    idx = np.flatnonzero(ok)
    nearest = idx[np.abs(np.arange(len(words))[:, None] - idx[None, :]).argmin(axis=1)]
    probs = probs[nearest]
    labels = smooth(probs.argmax(axis=1).tolist(), min_run)
    out = []
    for lab, a, b in _runs(labels):
        out.append(
            Span(
                start=words[a][0],
                end=words[b - 1][1],
                cls=CLASSES[lab],
                confidence=round(float(probs[a:b, lab].mean()), 4),
            )
        )
    return out
