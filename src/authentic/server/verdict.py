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

Highlights (`spans_from_word_probs`): each sentence takes the most likely class of its words' mean class
probabilities, then runs shorter than `MIN_RUN` words fold into their longer neighbour. They are drawn whatever the
verdict.
"""

from __future__ import annotations

import math
import re

import numpy as np

from authentic.server.schema import MIN_WORDS, Span

CLASSES = ("human", "ai_assisted", "ai_generated")
WORD = re.compile(r"\S+")
MIXED_INVOLVEMENT = 0.5
# Runs of fewer words than this fold into a neighbour after the sentence vote. Chosen with sentence voting on v1-j's
# validation splices, from folds of 1-15 words: word F1 doesn't move up to 10, and 8 is the longest fold that loses
# no boundary F1 against voting alone, while it cuts human-only documents with any highlight from 22% to 17%.
MIN_RUN = 8
# A sentence ends after a word ending in . ! or ? (closing quotes and brackets allowed), or at a line break.
SENTENCE_END = re.compile(r"[.!?][\"'”’)\]]*$")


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


def sentence_ids(text: str, words: list[tuple[int, int]]) -> list[int]:
    """A sentence number per word: a new sentence starts after a word ending in . ! or ? (closing quotes and
    brackets allowed), or across a line break. `extension/src/engine/spans.ts` (`sentenceIds`) mirrors it."""
    ids, cur = [], 0
    for i, (a, _) in enumerate(words):
        if i and (
            SENTENCE_END.search(text[words[i - 1][0] : words[i - 1][1]])
            or "\n" in text[words[i - 1][1] : a]
        ):
            cur += 1
        ids.append(cur)
    return ids


def sentence_vote(probs: np.ndarray, ids: list[int]) -> np.ndarray:
    """Each word gets its sentence's mean class probabilities (summed in word order, as the extension does)."""
    ids_ = np.asarray(ids, dtype=np.int64)
    n = int(ids_.max()) + 1 if len(ids_) else 0
    sums = np.zeros((n, probs.shape[1]))
    np.add.at(sums, ids_, probs)
    return (sums / np.bincount(ids_, minlength=n)[:, None])[ids_]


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
    text: str, words: list[tuple[int, int]], probs: np.ndarray, min_run: int = MIN_RUN
) -> list[Span]:
    """Spans from per-word class probabilities (n_words x 3, rows may be NaN for unscored words) of `text`.

    An unscored word takes its nearest scored neighbour's probabilities. Each sentence then takes the most likely
    class of its words' mean probabilities, and runs shorter than `min_run` words fold into their longer
    neighbour. Voting by sentence raised word F1 on v1-j's validation splices from 0.716 to 0.735 and boundary F1
    from 0.234 to 0.316, and halved the human-only documents with any highlight: averaging over a sentence absorbs
    the left-to-right backbone's lag at passage edges, and snaps edges to sentence ends.
    """
    probs = np.asarray(probs, dtype=np.float64).reshape(len(words), len(CLASSES))
    ok = ~np.isnan(probs).any(axis=1)
    if not ok.any():
        return []
    idx = np.flatnonzero(ok)
    nearest = idx[np.abs(np.arange(len(words))[:, None] - idx[None, :]).argmin(axis=1)]
    probs = probs[nearest]
    voted = sentence_vote(probs, sentence_ids(text, words))
    labels = smooth(voted.argmax(axis=1).tolist(), min_run)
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
