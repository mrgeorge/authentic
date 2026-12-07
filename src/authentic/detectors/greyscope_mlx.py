"""Greyscope v2, 4-bit MLX build (yaoandy107/greyscope-v2-qwen3.5-4b-mlx-4bit): Apple-silicon native, 2.4 GB.

Same model, prompt template and CORN decoding as the bf16 build in authentic.detectors.classifiers. The repo
ships its own `mlx_model.py`, which mlx_lm would import and run; we never execute it. The architecture is
small enough to define here: mlx_lm's Qwen3.5 text backbone with its LM head replaced by a linear `score`
head read at the last token.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from tqdm import tqdm

from authentic.detectors.classifiers import greyscope_clean

REPO = "yaoandy107/greyscope-v2-qwen3.5-4b-mlx-4bit"


def _classes():
    from mlx import nn
    from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs

    class Model(TextModel):
        def __init__(self, args):
            super().__init__(args)
            if hasattr(self, "lm_head"):
                del self.lm_head
            self.score = nn.Linear(
                args.hidden_size, 3, bias=False
            )  # n_buckets - 1 CORN tasks

        def __call__(self, inputs):
            return self.score(self.model(inputs)[:, -1, :])

    return Model, TextModelArgs


class GreyscopeMLX:
    probability_scores = frozenset({"p_ai"})

    def __init__(self, name: str = "greyscope-v2-mlx4", repo: str = REPO):
        import json

        from huggingface_hub import snapshot_download
        from mlx_lm.utils import load_model
        from transformers import AutoTokenizer

        self.name = name
        path = Path(snapshot_download(repo))
        self.calib = json.loads((path / "calibration.json").read_text())
        # model_file=None: build our own classes instead of importing the repo's mlx_model.py.
        model_cls, args_cls = _classes()
        self.model, _ = load_model(
            path,
            model_config={"model_file": None},
            get_model_classes=lambda config: (model_cls, args_cls),
        )
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        prefix, suffix = self.calib["prompt_template"].split("{text}")
        self.prefix = self.tokenizer.encode(prefix, add_special_tokens=False)
        self.suffix = self.tokenizer.encode(suffix, add_special_tokens=False)
        self.max_text = self.calib["max_length"] - len(self.prefix) - len(self.suffix)

    def _one(self, text: str) -> float:
        import mlx.core as mx

        # Truncate the passage, not the template: the head reads the token after "Answer: ".
        body = self.tokenizer.encode(greyscope_clean(text), add_special_tokens=False)[
            : self.max_text
        ]
        logits = self.model(mx.array(self.prefix + body + self.suffix)[None]).astype(
            mx.float32
        )
        gt = mx.cumprod(mx.sigmoid(logits), axis=-1)
        p = float(gt.mean())
        mx.clear_cache()
        return p

    def score(self, texts: Sequence[str]) -> dict[str, np.ndarray]:
        return {
            "p_ai": np.array(
                [self._one(t) for t in tqdm(texts, desc=self.name, leave=False)]
            )
        }
