"""A deliberately simple stylometric baseline: density of well-known "AI tells" per 100 words.

This exists only as the floor that learned detectors must clear. It is not part of the product.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np

_PATTERNS = [
    r"—",  # em dash
    r"\b(?:it'?s|this is|that'?s) not (?:just |only |about )?[^.,;\n]{1,60}[,;—-]+\s*(?:it'?s|but)\b",
    (
        r"\b(?:delve|tapestry|testament|landscape|leverag\w*|crucial|pivotal|seamless\w*|robust|elevate|"
        r"underscore\w*|foster\w*|navigat\w*|realm|intricate|multifaceted|game[- ]changer|unlock\w*)\b"
    ),
    r"\b(?:moreover|furthermore|additionally|in conclusion|ultimately|importantly)\b",
    r"^\s*(?:[✅✨\U0001F449\U0001F680\U0001F4A1\U0001F525➡•]|\d+[.)])\s",  # emoji/numbered bullets
    r"\b(?:here'?s the thing|let that sink in|the result\?|the lesson\?|game changer)\b",
]
_RE = [re.compile(p, re.IGNORECASE | re.MULTILINE) for p in _PATTERNS]
_WORD = re.compile(r"\S+")


class AITellDensity:
    name = "heuristic"
    probability_scores = frozenset()

    def score(self, texts: Sequence[str]) -> dict[str, np.ndarray]:
        out = []
        for t in texts:
            n = max(1, len(_WORD.findall(t)))
            hits = sum(len(r.findall(t)) for r in _RE)
            out.append(100.0 * hits / n)
        return {"tell_density": np.array(out, dtype=float)}
