import mlx.core as mx
import numpy as np
from mlx_lm.models.gated_delta import gated_delta_ops

from authentic.model.gdn import gated_delta_chunked


def _inputs(T, B=2, Hk=2, Hv=4, D=32, seed=0):
    mx.random.seed(seed)
    q = mx.random.normal((B, T, Hk, D)) * D**-0.5
    k = mx.random.normal((B, T, Hk, D))
    k = k / mx.linalg.norm(k, axis=-1, keepdims=True)
    v = mx.random.normal((B, T, Hv, D))
    g = mx.random.uniform(0.6, 1.0, (B, T, Hv))
    beta = mx.random.uniform(0.0, 1.0, (B, T, Hv))
    state = mx.random.normal((B, Hv, D, D)) * 0.1
    return q, k, v, g, beta, state


def test_matches_sequential_reference():
    for T in (1, 17, 64, 150):
        args = _inputs(T)
        y0, s0 = gated_delta_ops(*args)
        y1, s1 = gated_delta_chunked(*args, chunk=16)
        np.testing.assert_allclose(np.array(y1), np.array(y0), atol=2e-4)
        np.testing.assert_allclose(np.array(s1), np.array(s0), atol=2e-4)


def test_gradients_match():
    q, k, v, g, beta, state = _inputs(40)

    def loss(f):
        return lambda v_: (f(q, k, v_, g, beta, state)[0] ** 2).sum()

    g0 = mx.grad(loss(gated_delta_ops))(v)
    g1 = mx.grad(loss(lambda *a: gated_delta_chunked(*a, chunk=16)))(v)
    np.testing.assert_allclose(np.array(g1), np.array(g0), atol=1e-3)


def test_fast_decay_has_finite_gradients():
    q, k, v, _, beta, state = _inputs(40)
    log_g = mx.full(beta.shape, -200.0)  # exp underflows to 0 in float32
    f = lambda lg: (
        gated_delta_chunked(q, k, v, None, beta, state, chunk=16, log_g=lg)[0] ** 2
    ).sum()
    grad = mx.grad(f)(log_g)
    assert np.isfinite(np.array(grad)).all()


def test_parallel_keys_stay_stable():
    # Identical keys, beta 1, no decay: the worst case for the in-chunk triangular inverse.
    q, k, v, g, beta, state = _inputs(128)
    k = mx.broadcast_to(k[:, :1], k.shape)
    g, beta = mx.ones_like(g), mx.ones_like(beta)
    y0, _ = gated_delta_ops(q, k, v, g, beta, state)
    y1, _ = gated_delta_chunked(q, k, v, g, beta, state, chunk=64)
    np.testing.assert_allclose(np.array(y1), np.array(y0), atol=1e-3)
