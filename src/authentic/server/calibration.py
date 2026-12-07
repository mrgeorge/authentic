"""Calibrated verdicts: per length bucket, a temperature for P(AI) and conformal bands on the scaled score.

A run's bands are fitted by `authentic.model.fit_calibration` and stored with it as `runs/models/<run>/calibration.json`:

- a text's bucket is the one with the largest `min_words` at most its word count (75, 100, 150, 250 for v1-f and v1-j);
  under the smallest there is no verdict;
- P(AI) is shown temperature-scaled, sigmoid(logit(p) / temperature), so it reads as a probability within the
  bucket;
- "likely AI" above `ai_above` (at most `alpha_human` of validation humans score higher), "likely human" below
  `human_below` (at most `alpha_ai` of validation AI texts score lower), "unsure" between. Both thresholds are on
  the scaled score.

The bands only hold for scores aggregated the way they were fitted: the maximum over 512-token windows (stride
384) from 250 words, one window below that. `load` refuses a file that says otherwise.
"""

from __future__ import annotations

import bisect
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from authentic.model.calibration import AI, HUMAN, Bands, apply_temperature

Band = Literal["ai", "human", "unsure"]
WINDOWED_FROM = 250  # words: from here the bands were fitted on max-over-windows scores of the whole text


class CalibrationMismatch(ValueError):
    pass


@dataclass(frozen=True)
class Bucket:
    min_words: int
    max_words: int | None  # the next bucket's min_words - 1; None for the last
    temperature: float
    ai_above: float
    human_below: float

    def scale(self, p: float) -> float:
        return float(apply_temperature(p, self.temperature))

    def band(self, scaled: float) -> Band:
        b = Bands(self.ai_above, self.human_below).decide(scaled)
        return "ai" if b == AI else "human" if b == HUMAN else "unsure"


@dataclass(frozen=True)
class Calibration:
    buckets: tuple[Bucket, ...]  # ascending min_words
    alpha_human: float  # promised share of humans in "likely AI"
    alpha_ai: float  # promised share of AI texts in "likely human"
    source: str
    calibrated: bool = (
        True  # False for the stub's made-up bands: its scores are not probabilities
    )

    def bucket(self, n_words: int) -> Bucket | None:
        i = bisect.bisect_right([b.min_words for b in self.buckets], n_words) - 1
        return self.buckets[i] if i >= 0 else None


def _buckets(rows: list[dict]) -> tuple[Bucket, ...]:
    rows = sorted(rows, key=lambda r: r["min_words"])
    out = []
    for i, r in enumerate(rows):
        nxt = rows[i + 1]["min_words"] - 1 if i + 1 < len(rows) else None
        t, hi, lo = (
            float(r["temperature"]),
            float(r["ai_above"]),
            float(r["human_below"]),
        )
        if not (t > 0 and math.isfinite(hi) and math.isfinite(lo) and 0 < lo <= hi < 1):
            raise CalibrationMismatch(f"bucket {r['min_words']}: unusable bands {r}")
        out.append(Bucket(int(r["min_words"]), nxt, t, hi, lo))
    return tuple(out)


def load(path: Path, window: int, stride: int) -> Calibration:
    """A run's calibration.json, checked against how the backend aggregates window scores."""
    d = json.loads(path.read_text())
    want = f"max over {window}-token windows, stride {stride}"
    agg = d.get("aggregation", {})
    if agg.get(str(WINDOWED_FROM)) != want:
        raise CalibrationMismatch(
            f"{path}: bands fitted on {agg!r}, but the backend scores {WINDOWED_FROM}+ word texts as the {want}"
        )
    return Calibration(
        buckets=_buckets(d["buckets"]),
        alpha_human=float(d["alpha_human"]),
        alpha_ai=float(d["alpha_ai"]),
        source=str(d.get("procedure", path)),
    )
