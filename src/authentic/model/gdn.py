"""Chunked gated delta rule for training Qwen3.5's linear-attention layers in MLX.

mlx_lm runs these layers with a Metal kernel that has no backward pass. In training mode it falls back to a
step-by-step loop that keeps a [heads, Dv, Dk] state for every token, which needs ~1.4 GB per layer for a
batch of 4 x 350 tokens. That is where the smoke test's 37 GB went.

This is the chunked (WY) form of the same recurrence, as in flash-linear-attention and the reference
`torch_chunk_gated_delta_rule` in transformers: inside a chunk of C tokens everything is a matmul, and a
state is kept only at chunk boundaries. Same outputs, differentiable, a fraction of the memory.

Recurrence, per head, with state S of shape [Dv, Dk] (mlx_lm's layout):
    S_t = g_t S_{t-1};  S_t += beta_t (v_t - S_t k_t) k_t^T;  y_t = S_t q_t
"""

from __future__ import annotations

import mlx.core as mx
from mlx import nn

CHUNK = 64  # a power of two (the block inverse halves it)


def _unit_lower_inverse(m: mx.array) -> mx.array:
    """(I - m)^-1 for strictly lower-triangular m, by recursive 2x2 blocks:
    [[A, 0], [C, D]]^-1 = [[A^-1, 0], [-D^-1 C A^-1, D^-1]].

    Same arithmetic as forward substitution, so it stays stable when keys are nearly parallel (the power-series
    product (I + m)(I + m^2)(I + m^4)... does not: its intermediate terms reach ~1e17 and cancel)."""
    return _inv(mx.eye(m.shape[-1], dtype=m.dtype) - m)


def _inv(t: mx.array) -> mx.array:
    c = t.shape[-1]
    if c == 1:
        return mx.ones_like(t)
    h = c // 2
    halves = _inv(
        mx.stack([t[..., :h, :h], t[..., h:, h:]], axis=-3)
    )  # both diagonal blocks at once
    ai, di = halves[..., 0, :, :], halves[..., 1, :, :]
    bl = -(di @ t[..., h:, :h] @ ai)
    top = mx.concatenate([ai, mx.zeros_like(ai)], axis=-1)
    return mx.concatenate([top, mx.concatenate([bl, di], axis=-1)], axis=-2)


def gated_delta_chunked(
    q, k, v, g, beta, state=None, chunk: int = CHUNK, *, log_g=None
):
    """Shapes as mlx_lm's gated_delta_ops: q, k [B, T, Hk, Dk]; v [B, T, Hv, Dv]; g, beta [B, T, Hv]
    (g is the multiplicative decay in (0, 1)); state [B, Hv, Dv, Dk]. Returns (y [B, T, Hv, Dv], state).

    Pass `log_g` instead of g in training: some heads decay so fast that g underflows to 0 in float32, and
    log(0) turns the backward pass into NaNs."""
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[-2:]
    dtype = q.dtype
    if (r := Hv // Hk) > 1:
        q = mx.repeat(q, r, -2)
        k = mx.repeat(k, r, -2)
    pad = (-T) % chunk
    # -> [B, H, T, D] in float32
    q, k, v = (
        mx.pad(x.astype(mx.float32), [(0, 0), (0, pad), (0, 0), (0, 0)]).transpose(
            0, 2, 1, 3
        )
        for x in (q, k, v)
    )
    # Padded steps: decay 1 (log 0) and beta 0, so they leave the state alone.
    logg = mx.log(g.astype(mx.float32)) if log_g is None else log_g.astype(mx.float32)
    logg = mx.pad(logg, [(0, 0), (0, pad), (0, 0)]).transpose(0, 2, 1)
    beta = mx.pad(beta.astype(mx.float32), [(0, 0), (0, pad), (0, 0)]).transpose(
        0, 2, 1
    )
    n = (T + pad) // chunk

    def chunks(x):
        return x.reshape(B, Hv, n, chunk, *x.shape[3:])

    q, k, v, logg, beta = map(chunks, (q, k, v, logg, beta))
    G = mx.cumsum(
        logg, axis=-1
    )  # [B, H, n, C], log of decay from chunk start through t (inclusive)
    tri = mx.tril(mx.ones((chunk, chunk), dtype=mx.bool_))
    strict = mx.tril(mx.ones((chunk, chunk), dtype=mx.bool_), k=-1)
    diff = G[..., :, None] - G[..., None, :]
    decay = mx.exp(
        mx.where(tri, diff, -mx.inf)
    )  # [.., C, C]: exp(G_i - G_j) for j <= i

    kb = k * beta[..., None]
    a = mx.where(strict, -(kb @ k.swapaxes(-1, -2)) * decay, 0.0)
    t_inv = _unit_lower_inverse(a)  # [.., C, C]
    u = t_inv @ (v * beta[..., None])  # [.., C, Dv]
    w = t_inv @ (kb * mx.exp(G)[..., None])  # [.., C, Dk]
    qk = mx.where(tri, (q @ k.swapaxes(-1, -2)) * decay, 0.0)

    # Recurrent state in [Dk, Dv] layout for the chunk loop.
    s = (
        mx.zeros((B, Hv, Dk, Dv), mx.float32)
        if state is None
        else state.astype(mx.float32).swapaxes(-1, -2)
    )
    ys = []
    for i in range(n):
        v_new = u[:, :, i] - w[:, :, i] @ s
        gi = G[:, :, i]
        ys.append((q[:, :, i] * mx.exp(gi)[..., None]) @ s + qk[:, :, i] @ v_new)
        last = gi[..., -1:]
        s = (
            s * mx.exp(last)[..., None]
            + (k[:, :, i] * mx.exp(last - gi)[..., None]).swapaxes(-1, -2) @ v_new
        )
    y = (
        mx.stack(ys, axis=2)
        .reshape(B, Hv, n * chunk, Dv)[:, :, :T]
        .transpose(0, 2, 1, 3)
    )
    return y.astype(dtype), s.swapaxes(-1, -2)


def patch_qwen3_5() -> None:
    """Route mlx_lm's Qwen3.5 training-mode path (use_kernel=False) through the chunked rule.

    Only for training without a cache: right padding is harmless there because the recurrence is causal."""
    from mlx_lm.models import gated_delta, qwen3_5

    orig = gated_delta.gated_delta_update

    def update(
        q, k, v, a, b, A_log, dt_bias, state=None, mask=None, *, use_kernel=True, **kw
    ):
        if use_kernel:
            return orig(
                q, k, v, a, b, A_log, dt_bias, state, mask, use_kernel=True, **kw
            )
        assert not kw.get("allow_neg_eigval") and kw.get("lower_bound") is None
        beta = mx.sigmoid(b)
        log_g = -mx.exp(A_log.astype(mx.float32)) * nn.softplus(a + dt_bias)
        return gated_delta_chunked(q, k, v, None, beta, state, log_g=log_g)

    qwen3_5.gated_delta_update = update
