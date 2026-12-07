"""The surprisal channel's pieces that don't need the backbone (`authentic.model.train`, v1-g)."""

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx_lm.tuner.lora import LoRALinear

from authentic.model.train import Detector, base_model, moving_mean


def test_moving_mean_averages_valid_tokens_in_a_centred_window():
    v = mx.array([[1.0, 2.0, 3.0, 4.0, 100.0]])
    valid = mx.array([[1.0, 1.0, 1.0, 1.0, 0.0]])  # the last token is padding
    got = np.array(moving_mean(v * valid, valid, 3))[0]
    # window of 3 centred on each token, padding left out of both sum and count
    np.testing.assert_allclose(got, [1.5, 2.0, 3.0, 3.5, 4.0])


def test_base_model_turns_lora_off_and_restores_it():
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = LoRALinear.from_base(nn.Linear(4, 4), r=2, scale=2.0)

        def __call__(self, x):
            return self.proj(x)

    m = Tiny()
    m.proj.lora_b = mx.ones_like(m.proj.lora_b)  # a trained adapter
    m.train()
    x = mx.ones((1, 4))
    plain = m.proj.linear(x)
    tuned = m(x)
    assert not mx.allclose(tuned, plain)
    with base_model(m) as base:
        assert not base.training
        assert mx.allclose(base(x), plain)
    assert m.training and m.proj.scale == 2.0
    assert mx.allclose(m(x), tuned)


def test_without_the_channel_the_detector_has_v1f_parameters():
    class Stub(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Linear(8, 8)

    names = lambda d: {
        k for k, _ in nn.utils.tree_flatten(d.parameters()) if not k.startswith("lm")
    }
    off, on = Detector(Stub(), 8), Detector(Stub(), 8, surprisal=True)
    assert names(off) == {
        "attn.weight",
        "attn.bias",
        "doc.weight",
        "doc.bias",
        "tok.layers.0.weight",
        "tok.layers.0.bias",
        "tok.layers.2.weight",
        "tok.layers.2.bias",
    }
    assert names(on) - names(off) == {
        f"{h}.layers.0.{p}" for h in ("s_tok", "s_doc") for p in ("weight", "bias")
    }
    assert off.doc.weight.shape == (2, 8) and on.doc.weight.shape == (2, 8 + 32)
