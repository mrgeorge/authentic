"""Training options on a tiny stand-in model: the probe (no LoRA) and starting from a finished run."""

import mlx.core as mx
from mlx import nn

from authentic.model import train as T
from authentic.model.train import Detector

H, V = 4, 16


class _Causal(nn.Module):
    """A causal stand-in for a decoder layer: each position becomes the sum of the states up to it."""

    is_linear = True

    def __call__(self, h, mask=None):
        return mx.cumsum(h, axis=1)


class _Text(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(V, H)
        self.layers = [_Causal()]

    def norm(self, h):
        return h


class _LanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _Text()


class _LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = _LanguageModel()


def test_the_probe_adds_no_lora_and_freezes_every_layer(monkeypatch):
    import mlx_lm
    import mlx_lm.tuner.utils as tu

    from authentic.model import gdn

    calls = []
    lm = _LM()
    lm.args = type("A", (), {"text_config": {"hidden_size": H}})()
    monkeypatch.setattr(mlx_lm, "load", lambda name: (lm, "tok"))
    monkeypatch.setattr(gdn, "patch_qwen3_5", lambda: None)
    monkeypatch.setattr(tu, "linear_to_lora_layers", lambda *a, **k: calls.append(a))
    got, _, hidden = T.load_backbone(0, 16, "any")
    assert calls == [] and hidden == H  # mlx_lm would read 0 layers as all of them
    bottom, top = Detector(got, H)._split()
    assert len(bottom) == 1 and len(top) == 0
    T.load_backbone(8, 16, "any")
    assert len(calls) == 1 and calls[0][1] == 8


def test_init_from_loads_a_runs_selected_weights(tmp_path):
    from mlx.utils import tree_flatten

    mx.random.seed(0)
    a = Detector(_LM(), H)
    mx.save_safetensors(
        str(tmp_path / "weights.safetensors"),
        dict(tree_flatten(a.trainable_parameters())),
    )
    mx.random.seed(1)
    b = Detector(_LM(), H)
    T.init_from(b, tmp_path)
    for (ka, va), (kb, vb) in zip(
        tree_flatten(a.trainable_parameters()),
        tree_flatten(b.trainable_parameters()),
        strict=True,
    ):
        assert ka == kb and mx.array_equal(va, vb)
