"""Operating points for the real backend: one stored threshold per run, with where it came from.

A threshold only means "flags 1% of validation humans" for scores aggregated the way it was set on. The v1
backend scores a whole text as the maximum over 512-token windows (stride 384, last window flush with the end,
as `authentic.model.train.windows`), so it only accepts a threshold set on that same aggregation
(`check_matches`). A text of at most 512 tokens has a single window, so one max-over-windows threshold covers
every length.

Set these from `authentic.eval.run` scores over the whole validation set, never from a run's during-training
`preds/`: those cover a stratified 2,000-row subsample (1,000 of v1-c's 2,292 validation humans), and for v1-c
gave 0.937 against 0.984 on all of validation at the same checkpoint and aggregation (first 512 tokens).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Aggregation = Literal["max", "first512"]


@dataclass(frozen=True)
class StoredThreshold:
    threshold: float
    fpr: float
    aggregation: Aggregation  # how a text's window scores become one P(AI)
    window: int  # tokens per window
    stride: int  # tokens between window starts (the last window is flush with the end)
    n_val: int  # validation texts the threshold was set on
    source: str


THRESHOLDS: dict[str, StoredThreshold] = {
    "v1-c": StoredThreshold(
        threshold=0.9880298972129822,
        fpr=0.01,
        aggregation="max",
        window=512,
        stride=384,
        n_val=4166,
        source=(
            "eval.run scores of all 4,166 validation texts at v1-c's selected checkpoint; first-512-token reference 0.9839842915534973"
        ),
    ),
    "v1-f": StoredThreshold(
        threshold=0.9688930511474609,
        fpr=0.01,
        aggregation="max",
        window=512,
        stride=384,
        n_val=2292,
        source=(
            "eval.run --detectors authentic-v1-f-win --testsets trainset --where \"split == 'val' and label == 0\" "
            "(all 2,292 validation humans, the same set as v1-c's, at v1-f's selected checkpoint, step 8000), "
            "scored on 2026-11-25; first-512-token reference 0.9652612209320068 from "
            "runs/scores/trainset/authentic-v1-f.parquet"
        ),
    ),
    "v1-j": StoredThreshold(
        threshold=0.9850917458534241,
        fpr=0.01,
        aggregation="max",
        window=512,
        stride=384,
        n_val=2292,
        source=(
            "all 2,292 validation humans, max over 512-token windows (stride 384): first-512 scores from "
            "runs/scores/trainset/authentic-v1-j.parquet, with the 1,150 multi-window rows from "
            "runs/check-v1j/mlx-win.parquet (tools/mlc/check_engine.py's MLX column). The fallback only: the run's "
            "calibrated bands are used when present"
        ),
    ),
}


class ThresholdMismatch(ValueError):
    pass


def check_matches(
    t: StoredThreshold, aggregation: str, window: int, stride: int
) -> None:
    """Refuse a threshold set on scores aggregated differently from how the backend scores."""
    want = (aggregation, window, stride)
    got = (t.aggregation, t.window, t.stride)
    if want != got:
        raise ThresholdMismatch(
            f"threshold {t.threshold} was set on (aggregation, window, stride) = {got}, but this backend scores "
            f"with {want}; its false-positive rate would not be {t.fpr:.0%}"
        )


def lookup(run: str) -> StoredThreshold:
    if run not in THRESHOLDS:
        raise ThresholdMismatch(
            f"no stored threshold for {run}: add one to authentic.server.thresholds (from eval.run scores over "
            "all of validation, aggregated as the backend scores), or pass --threshold with "
            "--threshold-aggregation"
        )
    return THRESHOLDS[run]
