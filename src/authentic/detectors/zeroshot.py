"""Zero-shot detectors from LLM token statistics, run locally with MLX.

One pass over two models of the same tokenizer family yields:

- binoculars       Hans et al., ICML 2024. log-PPL under the performer divided by the cross-entropy of
                   the performer's predictions against the observer's next-token distribution. Lower =
                   more machine-like, so we negate it.
- fastdetectgpt    Bao et al., ICLR 2024, analytic form. Log-likelihood of the text under the scoring
                   model (observer), standardized by its expectation and variance when tokens are drawn
                   from the sampling model (performer). Higher = more machine-like.
- fastdetectgpt_1m Same with a single model (observer for both roles).
- loglik           mean token log-likelihood under the observer (the classic perplexity baseline).
- logrank          negative mean log-rank of each token under the observer (GLTR-style).

Conventions follow the reference implementations (github.com/ahans30/Binoculars,
github.com/baoguangsheng/fast-detect-gpt): observer = base model, performer = instruct model.
"""

from __future__ import annotations

from collections.abc import Sequence

import mlx.core as mx
import numpy as np
from mlx_lm import load
from tqdm import tqdm

SCORE_NAMES = ("binoculars", "fastdetectgpt", "fastdetectgpt_1m", "loglik", "logrank")


def token_stats(
    obs_logits: mx.array, perf_logits: mx.array, targets: mx.array
) -> dict[str, float]:
    """All statistics for one sequence. Logits are [T, V] predicting `targets` [T]."""
    lo = obs_logits.astype(mx.float32)
    lp = perf_logits.astype(mx.float32)
    logp_o = lo - mx.logsumexp(lo, axis=-1, keepdims=True)
    logp_p = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
    p_o, p_p = mx.exp(logp_o), mx.exp(logp_p)

    idx = targets[:, None]
    ll_o = mx.take_along_axis(logp_o, idx, axis=-1)[:, 0]
    ll_p = mx.take_along_axis(logp_p, idx, axis=-1)[:, 0]

    # Binoculars: ppl from performer, cross-perplexity = H(observer probs, performer log-probs)
    log_ppl = -mx.mean(ll_p)
    x_ppl = mx.mean(-mx.sum(p_o * logp_p, axis=-1))

    # Fast-DetectGPT analytic: sampling dist q, scoring log-probs s
    def fdg(q, s, ll):
        mu = mx.sum(q * s, axis=-1)
        var = mx.sum(q * s * s, axis=-1) - mu * mu
        return (mx.sum(ll) - mx.sum(mu)) / mx.sqrt(mx.sum(var))

    # rank of the observed token (1 = argmax)
    rank = mx.sum(lo > mx.take_along_axis(lo, idx, axis=-1), axis=-1) + 1

    out = {
        "binoculars": -(log_ppl / x_ppl),
        "fastdetectgpt": fdg(p_p, logp_o, ll_o),
        "fastdetectgpt_1m": fdg(p_o, logp_o, ll_o),
        "loglik": mx.mean(ll_o),
        "logrank": -mx.mean(mx.log(rank.astype(mx.float32))),
    }
    mx.eval(out)
    return {k: float(v.item()) for k, v in out.items()}


class ZeroShotPair:
    """Observer/performer model pair (same tokenizer) scored with MLX."""

    probability_scores = frozenset()

    def __init__(self, observer: str, performer: str, name: str, max_tokens: int = 512):
        self.name = name
        self.max_tokens = max_tokens
        self.observer, self.tokenizer = load(observer)
        self.performer, perf_tok = load(performer)
        if perf_tok.vocab_size != self.tokenizer.vocab_size:
            raise ValueError("observer and performer must share a tokenizer")
        mx.set_cache_limit(2 * 1024**3)

    def _score_one(self, text: str) -> dict[str, float]:
        ids = self.tokenizer.encode(text, add_special_tokens=False)[: self.max_tokens]
        if len(ids) < 3:
            return dict.fromkeys(SCORE_NAMES, float("nan"))
        x = mx.array(ids)[None]
        lo = self.observer(x)[0, :-1]
        lp = self.performer(x)[0, :-1]
        out = token_stats(lo, lp, mx.array(ids[1:]))
        # Each text materializes ~a dozen float32 [T, 248k-vocab] arrays (~0.5 GB each). MLX's allocator
        # keeps freed buffers for reuse, which grew to 35 GB and pushed the machine into swap.
        mx.clear_cache()
        return out

    def token_stats(
        self, text: str, window: int = 512, context: int = 128
    ) -> dict[str, np.ndarray]:
        """Per-token statistics over the whole text, for span-level scoring.

        Long texts are scored in overlapping windows: each window after the first re-reads `context` tokens
        of left context and only keeps scores for the tokens after them. Returns character offsets
        (`start`, `end`) and, per token, observer/performer log-likelihoods (`ll_o`, `ll_p`), the
        Binoculars cross-entropy term (`xent`) and the observer's entropy (`ent_o`). The first token has
        no left context and gets NaN.
        """
        enc = self.tokenizer._tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True
        )
        ids = enc["input_ids"]
        n = len(ids)
        out = {k: np.full(n, np.nan) for k in ("ll_o", "ll_p", "xent", "ent_o")}
        s = 0
        while True:
            chunk = ids[s : s + window]
            if len(chunk) >= 2:
                x = mx.array(chunk)[None]
                lo = self.observer(x)[0, :-1].astype(mx.float32)
                lp = self.performer(x)[0, :-1].astype(mx.float32)
                logp_o = lo - mx.logsumexp(lo, axis=-1, keepdims=True)
                logp_p = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
                p_o = mx.exp(logp_o)
                idx = mx.array(chunk[1:])[:, None]
                stats = {
                    "ll_o": mx.take_along_axis(logp_o, idx, axis=-1)[:, 0],
                    "ll_p": mx.take_along_axis(logp_p, idx, axis=-1)[:, 0],
                    "xent": -mx.sum(p_o * logp_p, axis=-1),
                    "ent_o": -mx.sum(p_o * logp_o, axis=-1),
                }
                mx.eval(stats)
                keep = 0 if s == 0 else context - 1  # tokens s+1+keep.. are new
                for k, v in stats.items():
                    out[k][s + 1 + keep : s + len(chunk)] = np.array(v)[keep:]
                mx.clear_cache()
            if s + window >= n:
                break
            s += window - context
        offs = np.array(enc["offset_mapping"], dtype=int).reshape(-1, 2)
        out["start"], out["end"] = offs[:, 0], offs[:, 1]
        return out

    def score(self, texts: Sequence[str]) -> dict[str, np.ndarray]:
        rows = [self._score_one(t) for t in tqdm(texts, desc=self.name, leave=False)]
        return {k: np.array([r[k] for r in rows], dtype=float) for k in SCORE_NAMES}
