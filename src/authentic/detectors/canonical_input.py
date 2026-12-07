"""Any detector, shown canonical text (authentic.data.canonical) instead of raw text."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from authentic.data.canonical import canonical
from authentic.detectors.base import Detector


class CanonicalInput:
    def __init__(self, inner: Detector, name: str):
        self.inner, self.name = inner, name
        self.probability_scores = inner.probability_scores

    def score(self, texts: Sequence[str]) -> dict[str, np.ndarray]:
        return self.inner.score([canonical(t) for t in texts])
