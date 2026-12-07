"""Train detector v1: Qwen3.5-2B-Base with LoRA, a document head and a token head, in MLX.

    uv run python -m authentic.model.train --name v1-smoke --steps 300 --eval-every 100

- **Data:** data/train/{train,val}.parquet from `make data`. Each training batch is half human, half AI rows,
  drawn uniformly within each label, or with `--sample kind` from one mix of document kinds for both labels
  (`--linkedin-share` then oversamples LinkedIn posts). Each pool is read in shuffled order and reshuffled once used
  up (`authentic.model.sampling`; the default since v1-c-norep). `--no-without-replacement` draws with replacement,
  and a config without the key (v1-b, v1-c) replays that way. Training texts are random 100-300-word crops (the baselines' lesson: optimize for
  paragraph-length text); validation uses each text's first 512 tokens, and again its first 100 words.
- **Heads**, on the backbone's last hidden states:
  - doc head: attention pooling, then two logits: P(AI) (BCE on the label) and AI involvement (BCE on a soft
    target: 0 human, 1 written from a brief or notes, the fraction of words changed for polished drafts).
    `--involvement two-part` replaces the second logit with two (see below);
  - token head: a 2-layer MLP over every token, 3 classes (human / AI-assisted / AI-generated). Human rows are
    all class 0 and generated rows all class 2. Polished rows carry no token targets unless `--span-labels`,
    which labels each word of a polished draft from a diff against its human source: kept runs human, rewritten
    words AI-assisted (`authentic.data.editspans`). Splices (round 2) always carry word labels: their kept human
    runs are class 0 and the inserted passage class 2, and their involvement target is the AI-written share of
    words. The token labels follow the crop. With `--crop-labels` (v1-f on) so do a splice's document label and
    involvement: a crop that keeps no inserted word is a human text, otherwise its involvement is the crop's
    AI-written share. Without it, both come from the whole row, so a quarter of splice crops are human-only
    texts labelled AI (as in v1-e).
- **Badge target** (`--badge-target mostly`, v1-i): the badge's P(AI) learns whether most of a text is
  AI-written. Texts at an AI share of words of 0.5 or more are AI, light edits under 0.2 are human, and the
  band between carries no document loss (`badge_targets`). Involvement and token targets are unchanged.
  Validation then also reports TPR at 1% FPR on mostly-AI, partly-AI and lightly edited texts, and checkpoint
  selection uses the mostly-AI one.
- **Two-part involvement** (`--involvement two-part`): P(edited | AI), trained on AI rows, and the extent of an
  edit, trained on polished rows only. With P(AI) they give a kind (human, edited, generated), and involvement is
  P(generated) + P(edited) x extent. The document loss plus the first part's is the three-way cross-entropy on
  kind, so P(AI) trains as before. Runs without the setting, and their checkpoints, have the single output.
- **Tracking:** Trackio (local only). Each run logs losses, learning rate, throughput, and validation AUROC and
  TPR at 1% FPR, overall, per generator, per workflow and per human kind, plus the git commit and the dataset
  version. At each validation it also logs P(AI) histograms and a table of examples to spot-check (the
  highest-scoring humans, the lowest-scoring AI texts, a random sample), and writes every row's scores to
  runs/models/<name>/preds/. `uv run trackio show --project authentic` opens the dashboard on localhost.
- **Other pipelines:** `--external SHARE` takes that share of each batch, human and AI in step, from
  data/external (`python -m authentic.data.external`). Its validation set holds out whole sources and generators,
  and checkpoint selection then weighs it equally with ours: the mean of our score and its TPR at 5% FPR (1% of
  its 1,000 humans is too few to select on).
- **Input:** every text is canonicalized first (authentic.data.canonical), at inference too, so the model can't
  read layout or typography; under canon-2 our own training documents also lose their titles (`training_view`).
  `--normalize none` is for ablations only. `--jitter` crops up to a fifth off texts
  shorter than the crop, so where a document starts and ends is no cue either. Run
  `python -m authentic.eval.shortcuts` on a new data version before training on it.
- **Memory:** `--micro N` computes each batch's gradient N texts at a time, grouped by length.
- **Checkpoints:** LoRA and head weights (safetensors) plus config.json in runs/models/<name>/: weights.safetensors
  is the best by validation TPR at 1% FPR (`--select full`, or `mean` of full-length and first-100-word text), and
  last.safetensors the latest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
import pandas as pd
from mlx import nn
from mlx.utils import tree_flatten, tree_map

from authentic import DATA_DIR, PROJECT_ROOT, RUNS_DIR
from authentic.data.canonical import INFERENCE, NORMALIZERS, VERSION_2, training_view
from authentic.data.editspans import (
    GENERATED,
    splice_labels,
    token_labels,
    word_labels,
)
from authentic.data.workdocs import LINKEDIN_KIND
from authentic.eval.metrics import (
    auroc,
    rate_above,
    regression,
    threshold_at_fpr,
    tpr_at_fpr,
)
from authentic.model.sampling import ByKind, ByLabel, HardNegatives, Mixed

BACKBONE = "Qwen/Qwen3.5-2B-Base"
# `--backbone`: the base model under the LoRA and heads. 2B is v1-a to v1-j; 4B is the scale-up (v1-k).
BACKBONES = {"2b": BACKBONE, "4b": "Qwen/Qwen3.5-4B-Base"}
RUNS = RUNS_DIR / "models"
MAX_TOKENS = 512
IGNORE = -100
N_CLASSES = 3  # human, AI-assisted, AI-generated
INVOLVEMENT = {"single": 1, "two-part": 2}  # logits after P(AI)'s


SURPRISAL_FEATURES = (
    6  # per token: surprisal and entropy, raw and averaged over 16 and 64 tokens
)
DOC_STATS = 6  # per text: mean and spread of surprisal, entropy and their difference
FEATURE_SCALE = 5.0  # nats; brings typical values near 1
FEATURE_CHUNK = (
    4  # rows per base-model pass: full-vocabulary logits are ~1 GB per row in float32
)


class base_model:
    """The backbone as it was before training: LoRA off and the fast inference kernel, restored on exit."""

    def __init__(self, lm: nn.Module):
        from mlx_lm.tuner.lora import LoRALinear

        self.lm = lm
        self.lora = [m for _, m in lm.named_modules() if isinstance(m, LoRALinear)]

    def __enter__(self):
        self.training, self.scales = self.lm.training, [m.scale for m in self.lora]
        for m in self.lora:
            m.scale = 0.0
        self.lm.eval()
        return self.lm

    def __exit__(self, *exc):
        for m, scale in zip(self.lora, self.scales):
            m.scale = scale
        self.lm.train(self.training)


def moving_mean(v: mx.array, valid: mx.array, width: int) -> mx.array:
    """Mean of `v` over the valid tokens in a centred window of `width`, per row."""
    c = mx.cumsum(mx.pad(v * valid, [(0, 0), (1, 0)]), axis=1)
    k = mx.cumsum(mx.pad(valid.astype(mx.float32), [(0, 0), (1, 0)]), axis=1)
    length = v.shape[1]
    lo = mx.clip(mx.arange(length) - width // 2, 0, length)
    hi = mx.clip(mx.arange(length) + (width - width // 2), 0, length)
    total = mx.take(c, hi, axis=1) - mx.take(c, lo, axis=1)
    count = mx.take(k, hi, axis=1) - mx.take(k, lo, axis=1)
    return total / mx.maximum(count, 1)


def _run(layers, h: mx.array) -> mx.array:
    """Decoder layers without a cache, as mlx_lm's Qwen3.5 model runs them: full-attention layers causal."""
    mask = "causal" if h.shape[1] > 1 else None
    for layer in layers:
        h = layer(h, mask=None if layer.is_linear else mask)
    return h


def _lm_head(lm: nn.Module, h: mx.array) -> mx.array:
    text = lm.language_model
    if text.args.tie_word_embeddings:
        return text.model.embed_tokens.as_linear(h)
    return text.lm_head(h)


def surprisal_features(
    lm: nn.Module, h0: mx.array, x: mx.array, n: mx.array, top
) -> tuple[mx.array, mx.array]:
    """Zero-shot signal from the frozen base model: (per-token features (B, L, 6), per-text stats (B, 6)).

    Token t's surprisal is -log p(x_t | x_<t) and its entropy that of the same predictive distribution, both
    from the backbone with LoRA off, so they are the Fast-DetectGPT / Binoculars inputs and don't drift as
    the detector trains. `h0` is the shared trunk's output (`Detector.trunk`); only the `top` layers, the
    ones with LoRA, run again here. The first token has no prediction and gets zeros (and is left out of the
    stats). Logits stay in bfloat16; the log-sum-exp and the entropy's sum accumulate in float32. Evaluated a
    few rows at a time and never differentiated.
    """
    rows = []
    text = lm.language_model.model
    with base_model(lm):
        for i in range(0, x.shape[0], FEATURE_CHUNK):
            xi = x[i : i + FEATURE_CHUNK]
            logits = _lm_head(lm, text.norm(_run(top, h0[i : i + FEATURE_CHUNK])))[
                :, :-1
            ]
            lse = mx.logsumexp(logits.astype(mx.float32), axis=-1)
            target = mx.take_along_axis(logits, xi[:, 1:, None], axis=-1).squeeze(-1)
            p = mx.softmax(logits, axis=-1, precise=True)
            ent = lse - (p * logits).astype(mx.float32).sum(-1)
            pair = mx.stack([lse - target.astype(mx.float32), ent], axis=-1)
            pair = mx.pad(pair, [(0, 0), (1, 0), (0, 0)])
            mx.eval(pair)
            rows.append(pair)
            del logits, lse, target, p, ent
    pair = mx.concatenate(rows) / FEATURE_SCALE
    length = x.shape[1]
    pos = mx.arange(length)[None]
    valid = ((pos < n[:, None]) & (pos > 0)).astype(mx.float32)
    s, e = pair[..., 0] * valid, pair[..., 1] * valid
    feats = (
        mx.stack(
            [s, e] + [moving_mean(v, valid, w) for w in (16, 64) for v in (s, e)],
            axis=-1,
        )
        * valid[..., None]
    )
    count = mx.maximum(valid.sum(1), 1)

    def mean_std(v):
        m = (v * valid).sum(1) / count
        return m, mx.sqrt(((v - m[:, None]) ** 2 * valid).sum(1) / count)

    stats = mx.stack([t for v in (s, e, s - e) for t in mean_std(v)], axis=-1)
    out = mx.stop_gradient(feats), mx.stop_gradient(stats)
    mx.eval(out)
    return out


class Detector(nn.Module):
    """`surprisal` adds the base model's per-token surprisal and entropy (`surprisal_features`): projected and
    joined to the hidden state for the token head, and as summary statistics beside the pooled state for the
    document head. Off, the model is exactly v1-f's shape, so earlier checkpoints load unchanged."""

    def __init__(
        self,
        lm: nn.Module,
        hidden: int,
        token_hidden: int = 256,
        involvement: str = "single",
        surprisal: bool = False,
    ):
        super().__init__()
        self.lm = lm
        self.surprisal = surprisal
        extra_tok, extra_doc = (64, 32) if surprisal else (0, 0)
        if surprisal:
            self.s_tok = nn.Sequential(
                nn.Linear(SURPRISAL_FEATURES, extra_tok), nn.GELU()
            )
            self.s_doc = nn.Sequential(nn.Linear(DOC_STATS, extra_doc), nn.GELU())
        self.attn = nn.Linear(hidden, 1)
        # [P(AI), involvement] or [P(AI), P(edited | AI), extent of the edit], all logits
        self.doc = nn.Linear(hidden + extra_doc, 1 + INVOLVEMENT[involvement])
        self.tok = nn.Sequential(
            nn.Linear(hidden + extra_tok, token_hidden),
            nn.GELU(),
            nn.Linear(token_hidden, N_CLASSES),
        )

    def _split(self):
        """(bottom, top) decoder layers: the bottom ones have no LoRA, so they are frozen and never need a
        gradient, and the surprisal pass can share their output."""
        from mlx_lm.tuner.lora import LoRALinear

        layers = self.lm.language_model.model.layers
        first = next(
            (
                i
                for i, layer in enumerate(layers)
                if any(isinstance(m, LoRALinear) for _, m in layer.named_modules())
            ),
            len(layers),
        )
        return layers[:first], layers[first:]

    def trunk(self, x: mx.array) -> mx.array:
        """Embeddings and the frozen bottom layers, with the fast inference kernel and no gradient."""
        bottom, _ = self._split()
        text = self.lm.language_model.model
        modes = [layer.training for layer in bottom]
        for layer in bottom:
            layer.eval()
        h = mx.stop_gradient(_run(bottom, text.embed_tokens(x)))
        for layer, mode in zip(bottom, modes):
            layer.train(mode)
        return h

    def prepare(self, x: mx.array, n: mx.array):
        """(trunk output, surprisal inputs or None), evaluated. Training computes these outside the gradient
        pass and hands them to `__call__`; inference lets `__call__` compute them."""
        h0 = self.trunk(x)
        feats = (
            surprisal_features(self.lm, h0, x, n, self._split()[1])
            if self.surprisal
            else None
        )
        mx.eval(h0)
        return h0, feats

    def __call__(self, x: mx.array, n: mx.array, prepared=None):
        h0, feats = self.prepare(x, n) if prepared is None else prepared
        text = self.lm.language_model.model
        # (B, L, H) final hidden states
        h = text.norm(_run(self._split()[1], h0)).astype(mx.float32)
        valid = mx.arange(x.shape[1])[None] < n[:, None]
        w = mx.where(valid, self.attn(h).squeeze(-1), -mx.inf)
        pooled = (mx.softmax(w, axis=-1)[..., None] * h).sum(1)
        tok_in = h
        if self.surprisal:
            tok_feats, doc_stats = feats
            pooled = mx.concatenate([pooled, self.s_doc(doc_stats)], axis=-1)
            tok_in = mx.concatenate([h, self.s_tok(tok_feats)], axis=-1)
        doc = self.doc(pooled)
        return doc[:, 0], doc[:, 1:], self.tok(tok_in)


def load_backbone(lora_layers: int, rank: int, backbone: str = BACKBONE):
    from mlx_lm import load
    from mlx_lm.tuner.utils import linear_to_lora_layers

    from authentic.model.gdn import patch_qwen3_5

    patch_qwen3_5()
    lm, tok = load(backbone)
    lm.freeze()
    # 0 trains the heads alone on the frozen backbone (a probe)
    if lora_layers:
        linear_to_lora_layers(
            lm, lora_layers, {"rank": rank, "scale": 2.0, "dropout": 0.0}
        )
    return lm, tok, lm.args.text_config["hidden_size"]


def crop_span(
    n_words: int,
    rng: np.random.Generator,
    lo: int = 100,
    hi: int = 300,
    jitter: float = 0.0,
) -> tuple[int, int]:
    """[start, end) of a random run of `lo` to `hi` words. `jitter` also cuts up to that share off shorter texts."""
    n = int(rng.integers(lo, hi + 1))
    if jitter:
        n = min(n, math.ceil(n_words * rng.uniform(1 - jitter, 1)))
    if n_words <= n:
        return 0, n_words
    start = int(rng.integers(0, n_words - n + 1))
    return start, start + n


def crop(
    text: str,
    rng: np.random.Generator,
    lo: int = 100,
    hi: int = 300,
    jitter: float = 0.0,
) -> str:
    """The text of `crop_span` (same random draws)."""
    words = text.split(" ")
    start, end = crop_span(len(words), rng, lo, hi, jitter)
    return " ".join(words[start:end])


def first_words(text: str, n: int) -> str:
    return " ".join(text.split(" ")[:n])


def doc_targets(
    rows: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(label, involvement, 1 if edited, token class or IGNORE) per row."""
    label = rows.label.to_numpy(np.float32)
    polish = (rows.workflow == "polish").to_numpy()
    # A splice's involvement is its AI-written share of words; its token classes come from word labels.
    partial = polish | (rows.workflow == "splice").to_numpy()
    inv = np.where(
        partial,
        rows.change.astype(float).fillna(0.5).clip(0, 1).to_numpy(np.float32),
        label,
    )
    tok = np.where(partial, IGNORE, np.where(label == 1, 2, 0))
    return label, inv.astype(np.float32), polish.astype(np.float32), tok


def follow_crop(
    targets: tuple[np.ndarray, ...], workflow: np.ndarray, labels: list
) -> tuple[np.ndarray, ...]:
    """Splice rows' label and involvement from the cropped words (`--crop-labels`, v1-f).

    A crop that keeps no inserted word is human text: label 0, involvement 0. Otherwise it is AI, with
    involvement equal to the crop's AI-written share. Other rows are unchanged.
    """
    label, inv, edited, tok = (a.copy() for a in targets)
    for i, (wf, lab) in enumerate(zip(workflow, labels)):
        if wf != "splice" or lab is None or not len(lab):
            continue
        share = float((lab == GENERATED).mean())
        label[i], inv[i] = float(share > 0), share
    return label, inv, edited, tok


BADGE_TARGETS = ("any", "mostly")
MOSTLY_AI, LIGHT_EDIT = 0.5, 0.2  # shares of a text's words written by AI


def ai_share(label: np.ndarray, inv: np.ndarray, workflow: np.ndarray) -> np.ndarray:
    """Share of each text's words written by AI: the involvement target for polished drafts and splices (after
    `follow_crop`, a splice crop's own share), 1 for other AI texts, 0 for humans."""
    partial = np.isin(workflow, ("polish", "splice"))
    return np.where(partial, inv, label).astype(np.float32)


def badge_targets(
    label: np.ndarray, inv: np.ndarray, workflow: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(badge label, weight in the document loss) for `--badge-target mostly` (v1-i).

    The badge's P(AI) learns whether most of a text is AI-written: label 1 at an AI share of MOSTLY_AI or more,
    0 under LIGHT_EDIT (a light edit reads as the human text it mostly is), and no document loss between,
    where either answer is defensible. Involvement and the token head still learn every edit.
    """
    share = ai_share(label, inv, workflow)
    badge = (share >= MOSTLY_AI).astype(np.float32)
    weight = np.where((share >= LIGHT_EDIT) & (share < MOSTLY_AI), 0.0, 1.0)
    return badge, weight.astype(np.float32)


def encode(tok, texts: list[str]) -> tuple[mx.array, mx.array]:
    ids = [tok.encode(t)[:MAX_TOKENS] for t in texts]
    length = max(map(len, ids))
    x = mx.array([i + [0] * (length - len(i)) for i in ids])
    return x, mx.array([len(i) for i in ids])


def involvement_loss(
    logits: mx.array, label: mx.array, inv: mx.array, edited: mx.array
) -> mx.array:
    """BCE on involvement, or with two parts on edited-or-generated (AI rows) plus the extent (edited rows).

    Both parts are averaged over every row, so they are a joint likelihood and add up across micro-batches.
    """
    bce = nn.losses.binary_cross_entropy
    if logits.shape[1] == 1:
        return bce(logits[:, 0], inv, with_logits=True).mean()
    # reduction="none": bce averages by default, and the masks need a loss per row.
    kind = bce(logits[:, 0], edited, with_logits=True, reduction="none") * label
    extent = bce(logits[:, 1], inv, with_logits=True, reduction="none") * edited
    return (kind + extent).mean()


def token_targets(
    tok, texts: list[str], cls: np.ndarray, labels: list, n: np.ndarray, length: int
) -> np.ndarray:
    """(rows, length) token classes, IGNORE past each text's end.

    A row with word labels (`authentic.data.editspans`) gives each token its word's class; any other row gives
    every token the row's class (IGNORE for a polished row without labels).
    """
    out = np.full((len(texts), length), IGNORE, dtype=np.int64)
    for i, (text, c, lab) in enumerate(zip(texts, cls, labels)):
        if lab is None:
            out[i, : n[i]] = c
            continue
        enc = tok._tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True
        )
        offsets = np.array(enc["offset_mapping"], dtype=np.int64).reshape(-1, 2)[: n[i]]
        assert len(offsets) == n[i], "offsets don't match the encoded tokens"
        out[i, : n[i]] = token_labels(offsets, text, lab)
    return out


def loss_fn(
    model,
    x,
    n,
    label,
    inv,
    edited,
    tok_tgt,
    w_inv: float,
    w_tok: float,
    prepared=None,
    doc_w=None,
):
    """`tok_tgt` is a class per row (every token gets it) or per token, (rows, length); IGNORE is skipped.
    `prepared` is `Detector.prepare`'s output, computed before the gradient pass. `doc_w` weighs each row's
    document loss (`badge_targets`); without it every row counts once."""
    p_logit, inv_logits, tok_logits = model(x, n, prepared)
    bce = nn.losses.binary_cross_entropy(
        p_logit, label, with_logits=True, reduction="none"
    )
    if doc_w is None:
        l_doc = bce.mean()
    else:
        l_doc = (bce * doc_w).sum() / mx.maximum(doc_w.sum(), 1)
    l_inv = involvement_loss(inv_logits, label, inv, edited)
    if tok_tgt.ndim == 1:
        tok_tgt = mx.broadcast_to(tok_tgt[:, None], x.shape)
    valid = (mx.arange(x.shape[1])[None] < n[:, None]) & (tok_tgt != IGNORE)
    tgt = mx.maximum(tok_tgt, 0)
    ce = nn.losses.cross_entropy(tok_logits, tgt)
    l_tok = (ce * valid).sum() / mx.maximum(valid.sum(), 1)
    return l_doc + w_inv * l_inv + w_tok * l_tok, (l_doc, l_inv, l_tok)


def accumulate(step_fn, parts: list[tuple[int, tuple]]):
    """(loss, (doc, inv, tok) losses, gradients) of a batch computed one micro-batch at a time.

    `parts` holds (rows, arguments) per micro-batch; each is weighted by its share of the rows and evaluated
    before the next, so only one graph is in memory at a time.
    """
    total = sum(n for n, _ in parts)
    out = None
    for n, args in parts:
        (loss, terms), grads = step_fn(*args)
        part = tree_map(lambda x, w=n / total: x * w, [loss, list(terms), grads])
        out = part if out is None else tree_map(lambda a, b: a + b, out, part)
        mx.eval(out)
    loss, terms, grads = out
    return loss, terms, grads


def document_scores(p_logit: mx.array, inv_logits: mx.array) -> dict[str, mx.array]:
    """p_ai and involvement, plus p_edited and edit_extent from a two-part head."""
    p, parts = mx.sigmoid(p_logit), mx.sigmoid(inv_logits)
    if parts.shape[1] == 1:
        return {"p_ai": p, "involvement": parts[:, 0]}
    edited, extent = parts[:, 0], parts[:, 1]
    return {
        "p_ai": p,
        "involvement": p * (1 - edited + edited * extent),
        "p_edited": p * edited,
        "edit_extent": extent,
    }


def predict_heads(
    model, tok, texts: list[str], batch: int = 16
) -> dict[str, np.ndarray]:
    """`document_scores` per text, in eval mode (the fast Metal kernel, no gradients)."""
    was_training = model.training
    model.eval()
    order = np.argsort(
        [len(t) for t in texts]
    )  # similar lengths per batch, less padding
    out: dict[str, np.ndarray] = {}
    for i in range(0, len(texts), batch):
        idx = order[i : i + batch]
        x, n = encode(tok, [texts[j] for j in idx])
        p, inv, _ = model(x, n)
        scores = document_scores(p, inv)
        mx.eval(scores)
        for k, v in scores.items():
            out.setdefault(k, np.empty(len(texts), np.float32))[idx] = np.array(v)
    model.train(was_training)
    return out


def make_sampler(cfg: dict, ours: pd.DataFrame, ext: pd.DataFrame | None = None):
    """The batch sampler a run's config describes (also used to replay which rows a run drew)."""
    replace = not cfg.get("without_replacement", False)
    if cfg["sample"] == "label":
        sampler = ByLabel(ours, replace)
    else:
        share = cfg.get("linkedin_share")
        sampler = ByKind(
            ours, None if share is None else {LINKEDIN_KIND: share}, replace
        )
    if ext is not None:
        sampler = Mixed(
            sampler, ByKind(ext, replace=replace), len(ours), cfg["external"]
        )
    return sampler


def windows(n: int, size: int = MAX_TOKENS, stride: int = 384) -> list[tuple[int, int]]:
    """[start, end) token windows: every `stride` tokens, the last one flush with the end."""
    if n <= size:
        return [(0, n)]
    starts = list(range(0, n - size, stride)) + [n - size]
    return [(s, s + size) for s in starts]


def predict_windowed(
    model, tok, texts: list[str], batch: int = 16
) -> dict[str, np.ndarray]:
    """`document_scores` over the whole text: 512-token windows (`windows`), P(AI) the highest window's.

    The maximum was chosen on validation, against the mean and the first window. The other outputs
    (involvement and its parts) are the mean over windows, which nothing has tested yet. A text of at most
    512 tokens gets the same scores as `predict_heads`.
    """
    was_training = model.training
    model.eval()
    ids = [tok.encode(t) for t in texts]
    parts = [(i, s, e) for i, x in enumerate(ids) for s, e in windows(len(x))]
    order = sorted(range(len(parts)), key=lambda k: parts[k][2] - parts[k][1])
    per: dict[str, np.ndarray] = {}
    for b in range(0, len(order), batch):
        idx = order[b : b + batch]
        rows = [ids[parts[k][0]][parts[k][1] : parts[k][2]] for k in idx]
        length = max(map(len, rows))
        x = mx.array([r + [0] * (length - len(r)) for r in rows])
        p, inv, _ = model(x, mx.array([len(r) for r in rows]))
        scores = document_scores(p, inv)
        mx.eval(scores)
        for k, v in scores.items():
            per.setdefault(k, np.empty(len(parts), np.float32))[idx] = np.array(v)
    model.train(was_training)
    doc = np.array([i for i, _, _ in parts])
    out = {}
    for k, v in per.items():
        frame = pd.Series(v).groupby(doc)
        out[k] = (
            (frame.max() if k == "p_ai" else frame.mean())
            .reindex(range(len(texts)))
            .to_numpy(np.float32)
        )
    return out


def predict_tokens(
    model, tok, text: str, batch: int = 4
) -> tuple[np.ndarray, np.ndarray]:
    """Token-head class probabilities for every token of `text` (already normalized), and each token's
    [start, end) character offsets in it. Texts over MAX_TOKENS are read in overlapping windows and a token's
    probabilities are averaged over the windows that contain it."""
    enc = tok._tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = (
        enc["input_ids"],
        np.array(enc["offset_mapping"], dtype=np.int64).reshape(-1, 2),
    )
    total = np.zeros((len(ids), N_CLASSES), np.float64)
    count = np.zeros(len(ids), np.int64)
    if not ids:
        return total.astype(np.float32), offsets
    was_training = model.training
    model.eval()
    spans = windows(len(ids))
    for i in range(0, len(spans), batch):
        part = spans[i : i + batch]
        length = max(e - s for s, e in part)
        x = mx.array([ids[s:e] + [0] * (length - (e - s)) for s, e in part])
        n = mx.array([e - s for s, e in part])
        _, _, logits = model(x, n)
        probs = np.array(mx.softmax(logits.astype(mx.float32), axis=-1))
        for (s, e), p in zip(part, probs):
            total[s:e] += p[: e - s]
            count[s:e] += 1
    model.train(was_training)
    return (total / count[:, None]).astype(np.float32), offsets


def predict(model, tok, texts: list[str], batch: int = 16) -> np.ndarray:
    return predict_heads(model, tok, texts, batch)["p_ai"]


def load_trainable(model: nn.Module, weights: dict[str, mx.array]) -> None:
    """Load a checkpoint of trainable parameters. A plain non-strict load would silently skip a mismatch."""
    want = {k: v.shape for k, v in tree_flatten(model.trainable_parameters())}
    got = {k: v.shape for k, v in weights.items()}
    if want != got:
        bad = sorted(k for k in want.keys() | got.keys() if want.get(k) != got.get(k))
        raise ValueError(
            f"checkpoint doesn't match the model at {len(bad)} keys: {bad[:5]}"
        )
    model.load_weights(list(weights.items()), strict=False)


def init_from(model: nn.Module, run: Path) -> None:
    """Load a finished run's selected trainable weights into a fresh model, to continue training it."""
    load_trainable(model, mx.load(str(run / "weights.safetensors")))
    print(f"initialized from {run.name}")


def load_run(name: str):
    """(model, tokenizer, normalizer) for a finished run in runs/models/<name>, in eval mode. The normalizer
    is the run's inference form (`canonical.INFERENCE`): canon-2 runs read canon-3, which also undoes
    homoglyphs."""
    run = RUNS / name
    cfg = json.loads((run / "config.json").read_text())
    if cfg["backbone"] not in BACKBONES.values() or cfg["max_tokens"] != MAX_TOKENS:
        raise ValueError(
            f"{name} was trained with an unknown backbone or a different token limit"
        )
    lm, tok, hidden = load_backbone(cfg["lora_layers"], cfg["rank"], cfg["backbone"])
    model = Detector(
        lm,
        hidden,
        involvement=cfg.get("involvement", "single"),
        surprisal=cfg.get("surprisal", False),
    )
    load_trainable(model, mx.load(str(run / "weights.safetensors")))
    model.eval()
    version = cfg.get("normalize", "none")
    return model, tok, INFERENCE.get(version, NORMALIZERS[version])


def evaluate(
    model, tok, val: pd.DataFrame, words: int | None
) -> tuple[dict, dict[str, np.ndarray], float]:
    """(metrics, `document_scores` per row, the threshold that flags 1% of humans)."""
    texts = (
        val.text.tolist()
        if words is None
        else [first_words(t, words) for t in val.text]
    )
    scores = predict_heads(model, tok, texts)
    s = scores["p_ai"]
    y = val.label.to_numpy()
    t = threshold_at_fpr(s[y == 0], 0.01)
    m = {
        "auroc": auroc(y, s),
        "tpr@1%": rate_above(s[y == 1], t),
        "tpr@5%": tpr_at_fpr(y, s, 0.05),
    }
    ai, hu = val.label == 1, val.label == 0
    # By AI share of words (whole document). Splices are left out: what share a cut view keeps varies.
    share = ai_share(y, doc_targets(val)[1], val.workflow.to_numpy())
    whole = ai.to_numpy() & (val.workflow != "splice").to_numpy()
    for name, lo, hi in (
        ("mostly", MOSTLY_AI, 2),
        ("partly", LIGHT_EDIT, MOSTLY_AI),
        ("light", 0, LIGHT_EDIT),
    ):
        rows = whole & (share >= lo) & (share < hi)
        if rows.any():
            m[f"tpr@1%/{name}"] = rate_above(s[rows], t)
    for col in ("generator", "workflow"):
        for k, idx in val[ai].groupby(col).groups.items():
            m[f"tpr@1%/{col}/{k}"] = rate_above(s[val.index.get_indexer(idx)], t)
    for k, idx in val[hu].groupby("kind").groups.items():
        m[f"fpr/kind/{k}"] = rate_above(s[val.index.get_indexer(idx)], t)
    # Involvement as a regression. Its target is measured on the whole document, so it is exact only for text
    # that isn't truncated. Over all rows it mostly measures human vs generated: read the polish numbers.
    target, polish = doc_targets(val)[1], (val.workflow == "polish").to_numpy()
    m["inv/mae"] = regression(target, scores["involvement"])["mae"]
    if polish.any():
        r = regression(target[polish], scores["involvement"][polish])
        m |= {f"inv/polish/{k}": v for k, v in r.items()}
    return m, scores, t


def stratified(rows: pd.DataFrame, limit: int, seed: int) -> pd.DataFrame:
    """Up to `limit` rows, half from each label."""
    if limit and limit < len(rows):
        rows = pd.concat(
            d.sample(min(len(d), limit // 2), random_state=seed)
            for _, d in rows.groupby("label")
        )
    return rows.reset_index(drop=True)


def examples(
    val: pd.DataFrame, s: np.ndarray, t: float, n: int = 15, seed: int = 0
) -> pd.DataFrame:
    """Rows to spot-check: the highest-scoring humans, the lowest-scoring AI texts, and a random sample."""
    d = val.assign(p_ai=s, flagged=s > t)
    hu, ai = d[d.label == 0], d[d.label == 1]
    parts = {
        "human, highest P(AI)": hu.nlargest(n, "p_ai"),
        "AI, lowest P(AI)": ai.nsmallest(n, "p_ai"),
        "random": d.sample(min(len(d), n), random_state=seed),
    }
    rows = pd.concat([x.assign(case=c) for c, x in parts.items()])
    rows["snippet"] = rows.text.str.slice(0, 400)
    cols = [
        "case",
        "id",
        "kind",
        "generator",
        "workflow",
        "change",
        "p_ai",
        "flagged",
        "snippet",
    ]
    return rows[cols].round({"p_ai": 4, "change": 2}).reset_index(drop=True)


def _git() -> str:
    head = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        capture_output=True,
        check=False,
        text=True,
        cwd=PROJECT_ROOT,
    )
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "src"],
        capture_output=True,
        check=False,
        text=True,
        cwd=PROJECT_ROOT,
    )
    return head.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument(
        "--backbone",
        choices=sorted(BACKBONES),
        default="2b",
        help="base model: Qwen3.5-2B-Base or 4B-Base",
    )
    ap.add_argument(
        "--lora-layers",
        type=int,
        default=16,
        help="top layers with LoRA; 0 trains the heads alone on the frozen backbone (a probe)",
    )
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--w-inv", type=float, default=0.5)
    ap.add_argument("--w-tok", type=float, default=0.5)
    ap.add_argument(
        "--span-labels",
        action="store_true",
        help="token targets on polished rows from a word diff against their human source (v1-d)",
    )
    ap.add_argument(
        "--crop-labels",
        action="store_true",
        help="splice crops take their label and involvement from the words they keep (v1-f)",
    )
    ap.add_argument(
        "--hard-negatives",
        metavar="PARQUET",
        help="human rows to oversample (authentic.data.hardneg mine), swapped in for same-kind human draws",
    )
    ap.add_argument(
        "--hard-share",
        type=float,
        default=0.15,
        help="probability a human draw of a kind with hard negatives is swapped for one",
    )
    ap.add_argument(
        "--badge-target",
        choices=BADGE_TARGETS,
        default="any",
        help="what the badge's P(AI) learns: any AI involvement, or mostly AI-written text (v1-i; selection "
        "then uses TPR on mostly-AI texts)",
    )
    ap.add_argument(
        "--surprisal",
        action="store_true",
        help="feed the frozen base model's per-token surprisal and entropy to both heads (v1-g)",
    )
    ap.add_argument(
        "--involvement",
        choices=tuple(INVOLVEMENT),
        default="single",
        help="one output on a soft target, or edited-or-generated plus the extent of an edit",
    )
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument(
        "--val-limit",
        type=int,
        default=2000,
        help="validate on a stratified sample of this many rows",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=0,
        help="training randomness: batches, crops, LoRA init",
    )
    ap.add_argument(
        "--val-seed",
        type=int,
        default=0,
        help="the stratified validation samples that pick the checkpoint; kept at 0 when only --seed varies, "
        "so seed reruns select on the same rows",
    )
    ap.add_argument(
        "--init-from",
        metavar="RUN",
        help="start from a finished run's selected weights (runs/models/RUN/weights.safetensors) instead of a fresh "
        "LoRA and heads; the optimizer starts fresh, so keep a warmup. Same architecture flags as RUN.",
    )
    ap.add_argument("--sample", choices=("label", "kind"), default="label")
    ap.add_argument(
        "--without-replacement",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="read each pool in shuffled order, so no row repeats until its pool is used up (the default since "
        "v1-c-norep; --no-without-replacement draws with replacement, as v1-b and v1-c did)",
    )
    ap.add_argument(
        "--linkedin-share",
        type=float,
        help="LinkedIn posts' share of each label (needs --sample kind)",
    )
    ap.add_argument(
        "--micro",
        type=int,
        help="texts per gradient pass; the batch's gradients are accumulated (default: the whole batch)",
    )
    ap.add_argument("--select", choices=("full", "mean"), default="full")
    ap.add_argument("--normalize", choices=tuple(NORMALIZERS), default=VERSION_2)
    ap.add_argument(
        "--jitter", type=float, default=0.0, help="cut up to this share off short texts"
    )
    ap.add_argument(
        "--external",
        type=float,
        metavar="SHARE",
        help="share of each batch from data/external, which then also counts in selection",
    )
    ap.add_argument("--external-val-limit", type=int, default=2000)
    args = ap.parse_args()
    if args.external is not None and not (
        0 < args.external < 1 and args.batch % 2 == 0
    ):
        ap.error("--external needs a share between 0 and 1 and an even --batch")
    if args.linkedin_share is not None and args.sample != "kind":
        ap.error("--linkedin-share needs --sample kind")
    if args.badge_target == "mostly" and args.involvement != "single":
        ap.error("--badge-target mostly needs the single involvement output")

    import trackio

    # MLX keeps freed buffers cached (wired, unswappable); left unbounded it grows past the ~25 GB peak and puts
    # a 48 GB machine under memory pressure.
    mx.set_cache_limit(2 * 1024**3)
    rng = np.random.default_rng(args.seed)
    mx.random.seed(args.seed)
    train = pd.read_parquet(DATA_DIR / "train" / "train.parquet")
    val = pd.read_parquet(DATA_DIR / "train" / "val.parquet")
    if (
        args.involvement == "two-part"
        and train.change[train.workflow == "polish"].isna().any()
    ):
        ap.error("--involvement two-part needs `change` on every polished row")
    val = stratified(val, args.val_limit, args.val_seed)
    normalize = NORMALIZERS[args.normalize]
    view = training_view if args.normalize == VERSION_2 else (lambda text: text)
    train["text"] = train.text.map(view).map(normalize)
    val["text"] = val.text.map(normalize)
    ours, ext = train, None
    if args.external is not None:
        ext, ext_val = (
            pd.read_parquet(DATA_DIR / "external" / f"{s}.parquet")
            for s in ("train", "val")
        )
        ext_val = stratified(ext_val, args.external_val_limit, args.val_seed)
        ext["text"], ext_val["text"] = (
            ext.text.map(normalize),
            ext_val.text.map(normalize),
        )
        train = pd.concat([ours, ext], ignore_index=True)
    hard = None
    if args.hard_negatives:
        # Hard negatives already in the frame (undrawn training rows) are used where they are; fresh documents
        # are appended, with our own documents' training view.
        mined = pd.read_parquet(args.hard_negatives)
        where = pd.Series(np.arange(len(train)), index=train.id)
        new = mined[~mined.id.isin(where.index)].copy()
        new["text"] = new.text.map(view).map(normalize)
        first = len(train)
        train = pd.concat(
            [train, new[[c for c in train.columns if c in new]]], ignore_index=True
        )
        hard = np.concatenate(
            [
                where[mined.id[mined.id.isin(where.index)]].to_numpy(),
                np.arange(first, len(train)),
            ]
        )
        print(f"hard negatives: {len(hard)} ({len(train) - first} appended)")
    # Word labels per row of `train` (None where there are none), on the text as the model sees it.
    # Splices always have them (the diff recovers the inserted passage); polished drafts with --span-labels.
    spans: list = [None] * len(train)
    source = ours[ours.workflow == "human"].set_index("human_doc_id").text
    for i, (wf, doc, text) in enumerate(
        zip(ours.workflow, ours.human_doc_id, ours.text)
    ):
        if wf == "splice":
            spans[i] = splice_labels(source[doc], text)
        elif wf == "polish" and args.span_labels:
            spans[i] = word_labels(source[doc], text)
    n_splice = int((ours.workflow == "splice").sum())
    print(
        f"word labels on {sum(s is not None for s in spans)} rows ({n_splice} splices)"
    )
    stats = (DATA_DIR / "train" / "stats.json").read_bytes()
    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)
    cfg = vars(args) | {
        "backbone": BACKBONES[args.backbone],
        "max_tokens": MAX_TOKENS,
        "git": _git(),
        "data": hashlib.sha256(stats).hexdigest()[:12],
        "n_train": len(train),
        "n_val": len(val),
        "select_on": f"val tpr@1%{'/mostly' if args.badge_target == 'mostly' else ''} ({args.select})",
    }
    if hard is not None:
        digest = hashlib.sha256(pd.util.hash_pandas_object(mined.id).values.tobytes())
        cfg |= {"hard_negatives_ids": digest.hexdigest()[:12], "n_hard": len(hard)}
    if ext is not None:
        ext_stats = (DATA_DIR / "external" / "stats.json").read_bytes()
        cfg |= {
            "external_data": hashlib.sha256(ext_stats).hexdigest()[:12],
            "n_external": len(ext),
            "select_on": f"mean of val tpr@1%{'/mostly' if args.badge_target == 'mostly' else ''} and external "
            f"val tpr@5% ({args.select})",
        }
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    lm, tok, hidden = load_backbone(
        args.lora_layers, args.rank, BACKBONES[args.backbone]
    )
    model = Detector(
        lm,
        hidden,
        involvement=args.involvement,
        surprisal=args.surprisal,
    )
    if args.init_from:
        init_from(model, RUNS / args.init_from)
    model.train()
    n_params = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    print(f"trainable params {n_params / 1e6:.1f}M; train {len(train)}, val {len(val)}")

    sched = optim.join_schedules(
        [
            optim.linear_schedule(1e-7, args.lr, args.warmup),
            optim.cosine_decay(args.lr, args.steps - args.warmup),
        ],
        [args.warmup],
    )
    opt = optim.AdamW(learning_rate=sched, weight_decay=0.01)
    step_fn = nn.value_and_grad(model, loss_fn)
    sampler = make_sampler(cfg, ours, ext)
    if hard is not None:
        sampler = HardNegatives(
            sampler,
            train.label.to_numpy(),
            train.kind.to_numpy(),
            hard,
            args.hard_share,
        )
    micro = args.micro or args.batch

    trackio.init(project="authentic", name=args.name, config=cfg, embed=False)
    best, t0, toks = -1.0, time.time(), 0
    hard_draws = np.zeros(len(train), int)
    for step in range(1, args.steps + 1):
        pos = sampler.draw(rng, args.batch)
        if hard is not None:
            np.add.at(hard_draws, pos[np.isin(pos, hard)], 1)
        rows = train.iloc[pos]
        texts, labels = [], []
        for p, t in zip(pos, rows.text):
            words = t.split(" ")
            s, e = crop_span(len(words), rng, jitter=args.jitter)
            texts.append(" ".join(words[s:e]))
            labels.append(None if spans[p] is None else spans[p][s:e])
        targets = doc_targets(rows)
        if args.crop_labels:
            targets = follow_crop(targets, rows.workflow.to_numpy(), labels)
        doc_w = None
        if args.badge_target == "mostly":
            badge, doc_w = badge_targets(
                targets[0], targets[1], rows.workflow.to_numpy()
            )
            targets = (badge, *targets[1:])
        order = np.argsort([len(t) for t in texts])
        batches = []
        for i in range(0, args.batch, micro):
            j = order[i : i + micro]
            x, n = encode(tok, [texts[k] for k in j])
            tgt = token_targets(
                tok,
                [texts[k] for k in j],
                targets[3][j],
                [labels[k] for k in j],
                np.array(n),
                x.shape[1],
            )
            part = [mx.array(a[j]) for a in targets[:3]] + [mx.array(tgt)]
            prepared = model.prepare(x, n)
            w = None if doc_w is None else mx.array(doc_w[j])
            batches.append(
                (len(j), (model, x, n, *part, args.w_inv, args.w_tok, prepared, w))
            )
            toks += int(n.sum())
        loss, parts, grads = accumulate(step_fn, batches)
        grads, gnorm = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        mx.eval(model.trainable_parameters(), opt.state, loss)
        if step % 10 == 0:
            dt = time.time() - t0
            log = {
                "loss": loss.item(),
                "loss/doc": parts[0].item(),
                "loss/inv": parts[1].item(),
                "loss/tok": parts[2].item(),
                "grad_norm": gnorm.item(),
                "lr": float(opt.learning_rate),
                "tokens_per_s": toks / dt,
                "peak_mem_gb": mx.get_peak_memory() / 1e9,
            }
            trackio.log(log, step=step)
            print(
                f"step {step} " + " ".join(f"{k} {v:.4g}" for k, v in log.items()),
                flush=True,
            )
            t0, toks = time.time(), 0
        if step % args.eval_every == 0 or step == args.steps:
            te = time.time()
            full, all_full, t_full = evaluate(model, tok, val, None)
            short, all_100, _ = evaluate(model, tok, val, 100)
            s_full, s_100 = all_full["p_ai"], all_100["p_ai"]
            m = {f"val/{k}": v for k, v in full.items()} | {
                f"val100/{k}": v for k, v in short.items()
            }
            if ext is not None:
                x_full, sx_full, _ = evaluate(model, tok, ext_val, None)
                x_100, sx_100, _ = evaluate(model, tok, ext_val, 100)
                m |= {f"ext/{k}": v for k, v in x_full.items()}
                m |= {f"ext100/{k}": v for k, v in x_100.items()}
            trackio.log(m, step=step)
            y = val.label.to_numpy()
            # Texts go only to the local Trackio store (never `trackio sync`/deploy this project: the LinkedIn
            # and Enron texts are for local use).
            trackio.log(
                {
                    "val/examples": trackio.Table(
                        dataframe=examples(val, s_full, t_full)
                    ),
                    "val/p_ai/human": trackio.Histogram(s_full[y == 0]),
                    "val/p_ai/ai": trackio.Histogram(s_full[y == 1]),
                },
                step=step,
            )
            (out / "preds").mkdir(exist_ok=True)
            heads = {
                f"{k}_{view}": v
                for view, d in (("full", all_full), ("100", all_100))
                for k, v in d.items()
                if k != "p_ai"
            }
            pd.DataFrame(
                {"id": val.id, "p_full": s_full, "p_100": s_100} | heads
            ).to_parquet(out / "preds" / f"step{step:05d}.parquet")
            key = "tpr@1%/mostly" if args.badge_target == "mostly" else "tpr@1%"
            score = m[f"val/{key}"]
            if args.select == "mean":
                score = (score + m[f"val100/{key}"]) / 2
            if ext is not None:
                pd.DataFrame(
                    {
                        "id": ext_val.id,
                        "p_full": sx_full["p_ai"],
                        "p_100": sx_100["p_ai"],
                    }
                ).to_parquet(out / "preds" / f"ext-step{step:05d}.parquet")
                other = m["ext/tpr@5%"]
                if args.select == "mean":
                    other = (other + m["ext100/tpr@5%"]) / 2
                score = (score + other) / 2
                print(
                    f"eval step {step} external: auroc {m['ext/auroc']:.4f} tpr@5% {m['ext/tpr@5%']:.3f} | "
                    f"100w auroc {m['ext100/auroc']:.4f} tpr@5% {m['ext100/tpr@5%']:.3f} | selection {score:.3f}",
                    flush=True,
                )
            print(
                f"eval step {step}: auroc {m['val/auroc']:.4f} tpr@1% {m['val/tpr@1%']:.3f} | 100w auroc "
                f"{m['val100/auroc']:.4f} tpr@1% {m['val100/tpr@1%']:.3f} ({time.time() - te:.0f}s)",
                flush=True,
            )
            weights = dict(tree_flatten(model.trainable_parameters()))
            mx.save_safetensors(str(out / "last.safetensors"), weights)
            if not math.isnan(score) and score > best:
                best = score
                mx.save_safetensors(str(out / "weights.safetensors"), weights)
                (out / "best.json").write_text(
                    json.dumps({"step": step} | m, indent=2) + "\n"
                )
            mx.clear_cache()
            t0, toks = time.time(), 0
    if hard is not None:  # draws of each hard negative over the whole run
        counts = pd.DataFrame(
            {"id": train.id.to_numpy()[hard], "draws": hard_draws[hard]}
        )
        counts.to_parquet(out / "hard_draws.parquet")
    trackio.finish()
    print(f"best {cfg['select_on']} {best:.3f}; weights in {out}")


if __name__ == "__main__":
    main()
