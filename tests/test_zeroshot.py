"""Check the MLX zero-shot statistics against a direct NumPy implementation of the papers' formulas."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from authentic.detectors.zeroshot import token_stats


def _log_softmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def _reference(lo, lp, y):
    lso, lsp = _log_softmax(lo), _log_softmax(lp)
    po, pp = np.exp(lso), np.exp(lsp)
    t = np.arange(len(y))
    ll_o, ll_p = lso[t, y], lsp[t, y]
    # Binoculars: log PPL_performer / X-PPL(observer probs, performer log-probs); negated
    bino = -((-ll_p.mean()) / (-(po * lsp).sum(-1)).mean())
    mu = (pp * lso).sum(-1)
    var = (pp * lso**2).sum(-1) - mu**2
    fdg = (ll_o.sum() - mu.sum()) / np.sqrt(var.sum())
    rank = (lo > lo[t, y][:, None]).sum(-1) + 1
    return {
        "binoculars": bino,
        "fastdetectgpt": fdg,
        "loglik": ll_o.mean(),
        "logrank": -np.log(rank).mean(),
    }


def test_token_stats_matches_reference():
    rng = np.random.default_rng(0)
    T, V = 17, 50
    lo = rng.normal(size=(T, V)).astype(np.float32)
    lp = (lo + rng.normal(scale=0.5, size=(T, V))).astype(np.float32)
    y = rng.integers(0, V, size=T)
    got = token_stats(mx.array(lo), mx.array(lp), mx.array(y))
    ref = _reference(lo.astype(np.float64), lp.astype(np.float64), y)
    for k, v in ref.items():
        assert got[k] == pytest.approx(v, rel=1e-4, abs=1e-4), k


def test_fastdetectgpt_prefers_likely_tokens():
    """Text made of each position's argmax token should score higher than random tokens."""
    rng = np.random.default_rng(1)
    T, V = 64, 100
    lo = rng.normal(scale=3, size=(T, V)).astype(np.float32)
    greedy = lo.argmax(-1)
    random = rng.integers(0, V, size=T)
    s_greedy = token_stats(mx.array(lo), mx.array(lo), mx.array(greedy))
    s_random = token_stats(mx.array(lo), mx.array(lo), mx.array(random))
    for k in ("binoculars", "fastdetectgpt", "fastdetectgpt_1m", "loglik", "logrank"):
        assert s_greedy[k] > s_random[k], k
