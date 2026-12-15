# ruff: noqa: SIM115  (one-shot script: files are read or written once)
"""Add the authentic v1 heads and their functions to mlc_llm's Qwen3.5 model (in place, on an unpatched file).

v1-f's shape (no `AUTHENTIC_MODEL`): `score(input_embeds, kv, rnn)` runs the whole model, LoRA merged into the
weights beforehand (merge_lora.py), and returns the doc logits [1, 2] and the token-head logits [1, s, 3].

Surprisal-channel runs (v1-j; train.Detector with `surprisal`): set `AUTHENTIC_MODEL` to the run's
`authentic-model.json` (written by make_source_lora.py) for both `convert_weight` and `compile`. MLC's compile
drops unknown config keys, hence the environment variable. The LoRA then stays unmerged, as rank-r adapters
beside the 4-bit base weights, so one copy of the weights serves both passes:
- `trunk(input_embeds, kv, rnn)`: embeddings through the layers below the first LoRA layer (shared);
- `base_top(h0, kv, rnn)`: the LoRA layers with LoRA off, then the final norm (the frozen base model);
- `vocab_stats(h, positions, next_ids)`: for each position t, over the full vocabulary of the base model's
  prediction there, [log-sum-exp, the logit of next_ids, sum of p * logit] as float32 [c, 3]. Called on a few
  dozen positions at a time, so no [s, vocab] matrix is ever held for a whole window;
- `score_top(h0, tok_feats [1, s, 6], doc_stats [1, 6], kv, rnn)`: the LoRA layers with LoRA on, the final
  norm, and the heads with the surprisal features (s_tok, s_doc).
The caller computes the features from `vocab_stats` (train.surprisal_features) and runs `base_top` and
`score_top` in separate KV/RNN sequences, since each runs the same layers.

With `"pool_mask": true` in `authentic-model.json` (make_source_lora.py writes it), `score` and `score_top` take one
more input, `pool_bias` [1, s, 1] float32, added to the attention pooling's logits: 0 at real tokens, -1e30 at
padding. The extension then pads every window to one of a few fixed lengths, so tvmjs reuses its GPU buffers
(extension/src/engine/pad.ts). The model is causal and the token head reads only the real rows, so with the bias the
padded outputs are the unpadded ones, as in training, which pads its batches and masks the pooling the same way.

  python patch_heads.py <site-packages>/mlc_llm/model/qwen35/qwen35_model.py
"""

import sys

p = sys.argv[1]
s = open(p).read()
assert "AuthenticHeads" not in s, "already patched: reinstall or restore the original qwen35_model.py first"

prelude = '''

# ---------------------------------------------------------------------------------------------------- authentic
import json as _json
import os as _os

# {"surprisal": bool, "lora": {"layers": [...], "rank": r, "scale": s}}; empty for v1-f's shape
AUTHENTIC = _json.load(open(_os.environ["AUTHENTIC_MODEL"])) if _os.environ.get("AUTHENTIC_MODEL") else {}
_LORA_ON = [False]  # set while tracing the function that runs with LoRA on


def _add_lora(module, name: str, n_in: int, n_out: int):
    """Unmerged LoRA beside `module.<name>`: y += scale * (x @ A) @ B. Stored as A^T [r, in] and B^T [out, r],
    nn.Linear's layout, the one MLC's matmul schedules expect."""
    r = AUTHENTIC["lora"]["rank"]
    setattr(module, f"{name}_lora_a", nn.Parameter((r, n_in)))
    setattr(module, f"{name}_lora_b", nn.Parameter((n_out, r)))


def _lora(module, name: str, x):
    """The LoRA term for `module.<name>` on input `x`, or None (LoRA off, or no adapter there)."""
    if not _LORA_ON[0] or not hasattr(module, f"{name}_lora_a"):
        return None
    a, b = getattr(module, f"{name}_lora_a"), getattr(module, f"{name}_lora_b")
    z = op.matmul(x.astype("float32"), op.permute_dims(a.astype("float32")))
    d = op.matmul(z, op.permute_dims(b.astype("float32"))) * AUTHENTIC["lora"]["scale"]
    return d.astype(x.dtype)


def _plus(y, d):
    return y if d is None else y + d


class Qwen35Embedding(nn.Embedding):'''


def sub(a, b, count=1):
    global s
    assert s.count(a) == count, (s.count(a), a)
    s = s.replace(a, b)


sub("\n\nclass Qwen35Embedding(nn.Embedding):", prelude)

# MLP: gate_up_proj fuses gate_proj and up_proj
sub(
    """    def forward(self, x: Tensor):
        concat_x1_x2 = self.gate_up_proj(x)
        x1, x2 = op.split(concat_x1_x2, 2, axis=-1)
        return self.down_proj(self.act_fn(x1) * x2)""",
    """    def forward(self, x: Tensor):
        concat_x1_x2 = self.gate_up_proj(x)
        dg = _lora(self, "gate_proj", x)
        if dg is not None:
            concat_x1_x2 = concat_x1_x2 + op.concat([dg, _lora(self, "up_proj", x)], dim=-1)
        x1, x2 = op.split(concat_x1_x2, 2, axis=-1)
        a = self.act_fn(x1) * x2
        return _plus(self.down_proj(a), _lora(self, "down_proj", a))""",
)
# full attention: c_attn fuses q_proj (with its output gate), k_proj and v_proj
sub(
    """        proj = self.c_attn(hidden_states)
""",
    """        proj = self.c_attn(hidden_states)
        dq = _lora(self, "q_proj", hidden_states)
        if dq is not None:
            proj = proj + op.concat(
                [dq, _lora(self, "k_proj", hidden_states), _lora(self, "v_proj", hidden_states)], dim=-1
            )
""",
)
sub(
    """        output = output * op.sigmoid(gate)
        return self.o_proj(output)""",
    """        output = output * op.sigmoid(gate)
        return _plus(self.o_proj(output), _lora(self, "o_proj", output))""",
)
# gated delta net: separate projections
sub(
    """        qkv = self.in_proj_qkv(hidden_states)
        z = self.in_proj_z(hidden_states)
        alpha = self.in_proj_a(hidden_states)
        beta_raw = self.in_proj_b(hidden_states)""",
    """        qkv = _plus(self.in_proj_qkv(hidden_states), _lora(self, "in_proj_qkv", hidden_states))
        z = _plus(self.in_proj_z(hidden_states), _lora(self, "in_proj_z", hidden_states))
        alpha = _plus(self.in_proj_a(hidden_states), _lora(self, "in_proj_a", hidden_states))
        beta_raw = _plus(self.in_proj_b(hidden_states), _lora(self, "in_proj_b", hidden_states))""",
)
sub(
    """        return self.out_proj(out_gated), state""",
    """        return _plus(self.out_proj(out_gated), _lora(self, "out_proj", out_gated)), state""",
)
# adapters on the LoRA layers
sub(
    """        self.tensor_parallel_shards = config.tensor_parallel_shards

    def forward(
        self,
        hidden_states: Tensor,
        paged_kv_cache: PagedKVCache,
        state: RNNState,
    ):""",
    """        self.tensor_parallel_shards = config.tensor_parallel_shards
        if layer_id in AUTHENTIC.get("lora", {}).get("layers", ()):
            H = config.hidden_size
            if self.layer_type == "full_attention":
                at = self.self_attn
                q_out = 2 * at.num_attention_heads * at.head_dim
                kv_out = at.num_key_value_heads * at.head_dim
                for name, n_in, n_out in (
                    ("q_proj", H, q_out),
                    ("k_proj", H, kv_out),
                    ("v_proj", H, kv_out),
                    ("o_proj", at.num_attention_heads * at.head_dim, H),
                ):
                    _add_lora(at, name, n_in, n_out)
            else:
                la = self.linear_attn
                for name in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
                    lin = getattr(la, name)
                    _add_lora(la, name, lin.in_features, lin.out_features)
            inter = self.mlp.intermediate_size
            for name, n_in, n_out in (("gate_proj", H, inter), ("up_proj", H, inter), ("down_proj", inter, H)):
                _add_lora(self.mlp, name, n_in, n_out)

    def forward(
        self,
        hidden_states: Tensor,
        paged_kv_cache: PagedKVCache,
        state: RNNState,
    ):""",
)

heads = '''
class AuthenticHeads(nn.Module):
    """authentic v1 heads on the final-norm hidden states, kept in float32 (train.Detector).

    attn pooling (H->1, softmax over positions), doc (H [+32] -> 2: p_ai and involvement logits), token head
    (H [+64] -> 256, exact GELU, 256 -> 3). With the surprisal channel, s_tok (6 -> 64, GELU) is joined to each
    token's state and s_doc (6 -> 32, GELU) to the pooled state."""

    def __init__(self, hidden_size: int):
        self.surprisal = bool(AUTHENTIC.get("surprisal"))
        extra_tok, extra_doc = (64, 32) if self.surprisal else (0, 0)
        self.attn_weight = nn.Parameter((1, hidden_size), "float32")
        self.attn_bias = nn.Parameter((1,), "float32")
        self.doc_weight = nn.Parameter((2, hidden_size + extra_doc), "float32")
        self.doc_bias = nn.Parameter((2,), "float32")
        self.tok0_weight = nn.Parameter((256, hidden_size + extra_tok), "float32")
        self.tok0_bias = nn.Parameter((256,), "float32")
        self.tok2_weight = nn.Parameter((3, 256), "float32")
        self.tok2_bias = nn.Parameter((3,), "float32")
        if self.surprisal:
            self.s_tok0_weight = nn.Parameter((extra_tok, 6), "float32")
            self.s_tok0_bias = nn.Parameter((extra_tok,), "float32")
            self.s_doc0_weight = nn.Parameter((extra_doc, 6), "float32")
            self.s_doc0_bias = nn.Parameter((extra_doc,), "float32")

    def to(self, dtype: Optional[str] = None):  # stay float32 whatever the model dtype
        pass

    def forward(
        self,
        h: Tensor,
        tok_feats: Optional[Tensor] = None,
        doc_stats: Optional[Tensor] = None,
        pool_bias: Optional[Tensor] = None,
    ):
        h = h.astype("float32")  # [1, s, H]
        w = op.matmul(h, op.permute_dims(self.attn_weight)) + self.attn_bias  # [1, s, 1]
        if pool_bias is not None:  # [1, s, 1]: 0, or -1e30 at padding (train.Detector's mask)
            w = w + pool_bias
        w = op.softmax(w, axis=1)
        pooled = op.sum(w * h, axis=1)  # [1, H]
        tok_in = h
        if self.surprisal:
            sd = op.gelu(op.matmul(doc_stats, op.permute_dims(self.s_doc0_weight)) + self.s_doc0_bias)  # [1, 32]
            pooled = op.concat([pooled, sd], dim=-1)
            st = op.gelu(op.matmul(tok_feats, op.permute_dims(self.s_tok0_weight)) + self.s_tok0_bias)  # [1, s, 64]
            tok_in = op.concat([h, st], dim=-1)
        doc = op.matmul(pooled, op.permute_dims(self.doc_weight)) + self.doc_bias  # [1, 2]
        z = op.matmul(tok_in, op.permute_dims(self.tok0_weight)) + self.tok0_bias  # [1, s, 256]
        z = op.gelu(z)
        tok = op.matmul(z, op.permute_dims(self.tok2_weight)) + self.tok2_bias  # [1, s, 3]
        return doc, tok


class Qwen35LMHeadModel(nn.Module):'''

sub("\nclass Qwen35LMHeadModel(nn.Module):", heads)
sub(
    "        self.model = Qwen35Model(config)\n",
    "        self.model = Qwen35Model(config)\n        self.authentic = AuthenticHeads(config.hidden_size)\n",
)
sub(
    "    def batch_decode(",
    '''    def score(
        self,
        input_embeds: Tensor,
        paged_kv_cache: PagedKVCache,
        rnn_state: RNNState,
        pool_bias: Optional[Tensor] = None,
    ):
        """One sequence: doc logits [1, 2] and token-head logits [1, s, 3] from the final-norm states."""
        op_ext.configure()
        hidden_states, rnn_state = self.model.forward(input_embeds, paged_kv_cache, rnn_state)
        doc, tok = self.authentic(hidden_states, None, None, pool_bias)
        return doc, tok, paged_kv_cache, rnn_state

    def _first_lora(self) -> int:
        return min(AUTHENTIC["lora"]["layers"])

    def _top(self, h, paged_kv_cache, rnn_state, lora: bool):
        _LORA_ON[0] = lora
        try:
            for layer in self.model.layers[self._first_lora() :]:
                h, rnn_state = layer.forward(h, paged_kv_cache, rnn_state)
        finally:
            _LORA_ON[0] = False
        return self.model.norm(h), rnn_state

    def trunk(self, input_embeds: Tensor, paged_kv_cache: PagedKVCache, rnn_state: RNNState):
        """Embeddings through the layers below the first LoRA layer: their output feeds both top passes."""
        op_ext.configure()
        h = input_embeds
        for layer in self.model.layers[: self._first_lora()]:
            h, rnn_state = layer.forward(h, paged_kv_cache, rnn_state)
        return h, paged_kv_cache, rnn_state

    def base_top(self, h0: Tensor, paged_kv_cache: PagedKVCache, rnn_state: RNNState):
        """The frozen base model's final-norm states (LoRA off)."""
        op_ext.configure()
        h, rnn_state = self._top(h0, paged_kv_cache, rnn_state, lora=False)
        return h, paged_kv_cache, rnn_state

    def vocab_stats(self, h: Tensor, positions: Tensor, next_ids: Tensor):
        """[c, 3] float32: log-sum-exp, the logit of next_ids, and sum(p * logit) over the vocabulary, at `positions`."""
        hc = op.take(h, positions, axis=1)  # [1, c, H]
        logits = self.model.embed_tokens.lm_head_forward(hc)  # [1, c, V] float32
        m = op.max(logits, axis=-1, keepdims=True)
        e = op.exp(logits - m)
        total = op.sum(e, axis=-1)  # [1, c]
        lse = op.log(total) + op.squeeze(m, axis=-1)
        mean_logit = op.sum(e * logits, axis=-1) / total
        w = self.model.embed_tokens(next_ids)  # [c, H], the same rows as the lm head's
        target = op.sum(op.squeeze(hc, axis=0).astype("float32") * w.astype("float32"), axis=-1)  # [c]
        c = target.shape[0]
        return op.concat(
            [op.reshape(lse, (c, 1)), op.reshape(target, (c, 1)), op.reshape(mean_logit, (c, 1))], dim=-1
        )

    def score_top(
        self,
        h0: Tensor,
        tok_feats: Tensor,
        doc_stats: Tensor,
        paged_kv_cache: PagedKVCache,
        rnn_state: RNNState,
        pool_bias: Optional[Tensor] = None,
    ):
        """Doc logits [1, 2] and token-head logits [1, s, 3]: the LoRA layers with LoRA on, then the heads."""
        op_ext.configure()
        h, rnn_state = self._top(h0, paged_kv_cache, rnn_state, lora=True)
        doc, tok = self.authentic(h, tok_feats, doc_stats, pool_bias)
        return doc, tok, paged_kv_cache, rnn_state

    def batch_decode(''',
)
packed = """                "$": {
                    "param_mode": "packed",
                    "effect_mode": "none",
                },"""
sub(
    '            "batch_decode": {',
    f"""            "score": {{
                "input_embeds": nn.spec.Tensor([1, "seq_len", self.hidden_size], self.dtype),
                "paged_kv_cache": nn.spec.Object(object_type=PagedKVCache),
                "rnn_state": nn.spec.Object(object_type=RNNState),
{packed}
            }},
            "batch_decode": {{""",
)
sub(
    "        return nn.spec.ModuleSpec.from_raw(mod_spec, self)",
    """        if AUTHENTIC.get("surprisal"):
            del mod_spec["score"]  # needs the features: score_top replaces it
            kv = {
                "paged_kv_cache": nn.spec.Object(object_type=PagedKVCache),
                "rnn_state": nn.spec.Object(object_type=RNNState),
            }
            h = nn.spec.Tensor([1, "seq_len", self.hidden_size], self.dtype)
            mod_spec["trunk"] = {"input_embeds": h, **kv, "$": {"param_mode": "packed", "effect_mode": "none"}}
            mod_spec["base_top"] = {"h0": h, **kv, "$": {"param_mode": "packed", "effect_mode": "none"}}
            mod_spec["vocab_stats"] = {
                "h": h,
                "positions": nn.spec.Tensor(["n_pos"], "int32"),
                "next_ids": nn.spec.Tensor(["n_pos"], "int32"),
                "$": {"param_mode": "packed", "effect_mode": "none"},
            }
            mod_spec["score_top"] = {
                "h0": h,
                "tok_feats": nn.spec.Tensor([1, "seq_len", 6], "float32"),
                "doc_stats": nn.spec.Tensor([1, 6], "float32"),
                **kv,
                "$": {"param_mode": "packed", "effect_mode": "none"},
            }
        if AUTHENTIC.get("pool_mask"):
            # the windows' padding out of the attention pooling (engine/pad.ts); the argument comes last, before
            # the packed weights, as in the method's signature, which is the order MLC passes them in
            for name in ("score", "score_top"):
                if name in mod_spec:
                    mod_spec[name]["pool_bias"] = nn.spec.Tensor([1, "seq_len", 1], "float32")
        return nn.spec.ModuleSpec.from_raw(mod_spec, self)""",
)
open(p, "w").write(s)
print("patched", p)
