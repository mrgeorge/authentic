"""Expected surprisal-channel features for test/engine.test.ts, from `train.surprisal_features` itself.

The function runs unchanged on the CPU, with a stand-in base model whose final hidden states are already the logits
(a small made-up vocabulary): no top layers, identity norm and head, nothing to switch off. That leaves exactly the
part the browser engine reimplements, which turns logits into features. The engine never sees logits. The compiled
model's `vocab_stats` reduces each position to three numbers (log-sum-exp, the next token's logit and the mean logit
under the softmax), so the fixture holds those, computed here in float64, alongside the features Python makes from
the logits. Rows of different lengths share one padded batch, as in training, so padding is covered too.

  uv run python extension/scripts/make_surprisal_parity.py
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

mx.set_default_device(mx.cpu)

from authentic.model import train

OUT = (
    Path(__file__).resolve().parents[1] / "test" / "fixtures" / "surprisal-parity.json"
)
VOCAB = 50
SEED = 20261128


class _Unchanged:
    """Stands in for train.base_model: the stand-in has no LoRA to switch off."""

    def __init__(self, lm):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def vocab_stats(logits: np.ndarray, ids: np.ndarray, n: int) -> np.ndarray:
    """What the compiled model's vocab_stats returns for positions 0..n-2: [lse, logit of ids[t+1], sum p*logit]."""
    z = logits[: n - 1].astype(np.float64)
    m = z.max(-1, keepdims=True)
    e = np.exp(z - m)
    total = e.sum(-1)
    lse = np.log(total) + m[:, 0]
    target = z[np.arange(n - 1), ids[1:n]]
    mean_logit = (e * z).sum(-1) / total
    return np.stack([lse, target, mean_logit], -1)


def batch(rng: np.random.Generator, lengths: list[int], width: int) -> list[dict]:
    b = len(lengths)
    # spread and peakedness vary by row, so surprisal and entropy cover a wide range
    scale = rng.uniform(0.5, 6.0, size=(b, 1, 1))
    logits = (rng.standard_normal((b, width, VOCAB)) * scale).astype(np.float32)
    peaks = rng.random((b, width)) < 0.3
    logits[peaks, rng.integers(0, VOCAB, int(peaks.sum()))] += 8.0
    ids = rng.integers(0, VOCAB, size=(b, width)).astype(np.int32)
    n = np.array(lengths, np.int32)
    ids[np.arange(width)[None] >= n[:, None]] = 0  # padding

    train.base_model = _Unchanged
    train._lm_head = lambda lm, h: h
    lm = SimpleNamespace(
        language_model=SimpleNamespace(model=SimpleNamespace(norm=lambda h: h))
    )
    feats, stats = train.surprisal_features(
        lm, mx.array(logits), mx.array(ids), mx.array(n), top=[]
    )
    feats, stats = np.array(feats), np.array(stats)
    return [
        {
            "n": int(k),
            "stats": [
                round(float(v), 7)
                for v in vocab_stats(logits[i], ids[i], int(k)).ravel()
            ]
            if k > 1
            else [],
            "tok": [round(float(v), 7) for v in feats[i, :k].ravel()],
            "doc": [round(float(v), 7) for v in stats[i]],
        }
        for i, k in enumerate(lengths)
    ]


def main() -> None:
    rng = np.random.default_rng(SEED)
    cases = batch(rng, [1, 2, 3, 8, 17, 33, 64, 65, 100], 100)
    cases += batch(rng, [512, 300, 129, 511], 512)
    OUT.write_text(
        json.dumps(
            {
                "about": "made by scripts/make_surprisal_parity.py from train.surprisal_features on synthetic logits",
                "feature_scale": train.FEATURE_SCALE,
                "cases": cases,
            }
        )
        + "\n"
    )
    print(f"{OUT}: {len(cases)} cases")


if __name__ == "__main__":
    main()
