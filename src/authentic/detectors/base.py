"""Detector interface.

A detector maps texts to one or more named score arrays (higher = more likely AI). Returning several
scores per call lets one forward pass produce a family of related statistics (e.g. Binoculars and
Fast-DetectGPT from the same two LLM passes); each named score is evaluated as its own variant.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np


class Detector(Protocol):
    name: str
    #: score names whose values are calibrated-ish probabilities in [0, 1] (ECE is reported for these)
    probability_scores: frozenset[str]

    def score(self, texts: Sequence[str]) -> dict[str, np.ndarray]: ...
