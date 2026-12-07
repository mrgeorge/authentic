"""Our own trained detectors (authentic.model.train), scored like any other detector.

Each run normalizes text the way it was trained (authentic.data.canonical), then reads the first 512 tokens.
With `windows=True` ("authentic-<run>-win") it reads the whole text in 512-token windows and P(AI) is the
highest window's (`authentic.model.train.predict_windowed`).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


class AuthenticMLX:
    probability_scores = frozenset({"p_ai"})

    def __init__(self, run: str, name: str, windows: bool = False):
        import mlx.core as mx

        from authentic.model.train import load_run

        mx.set_cache_limit(2 * 1024**3)
        self.name = name
        self.windows = windows
        self.model, self.tokenizer, self.normalize = load_run(run)

    def score(self, texts: Sequence[str]) -> dict[str, np.ndarray]:
        import mlx.core as mx

        from authentic.model.train import predict_heads, predict_windowed

        texts = [self.normalize(t) for t in texts]
        predict = predict_windowed if self.windows else predict_heads
        scores = predict(self.model, self.tokenizer, texts)
        mx.clear_cache()
        return scores
