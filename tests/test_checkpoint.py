import mlx.core as mx
import pytest
from mlx import nn
from mlx.utils import tree_flatten

from authentic.model.train import accumulate, load_trainable


def _model():
    m = nn.Sequential(nn.Linear(3, 4), nn.Linear(4, 2))
    m.layers[0].freeze()
    return m


def test_load_trainable_round_trips():
    src, dst = _model(), _model()
    load_trainable(dst, dict(tree_flatten(src.trainable_parameters())))
    assert mx.array_equal(src.layers[1].weight, dst.layers[1].weight)


def test_load_trainable_rejects_missing_and_misshapen_keys():
    good = dict(tree_flatten(_model().trainable_parameters()))
    missing = dict(list(good.items())[1:])
    wrong = good | {"layers.1.weight": mx.zeros((3, 3))}
    for bad in (missing, wrong):
        with pytest.raises(ValueError, match="doesn't match"):
            load_trainable(_model(), bad)


def test_micro_batches_give_the_full_batch_gradient():
    model = _model()

    def loss_fn(m, x):
        per_row = (m(x) ** 2).mean(-1)
        loss = per_row.mean()
        return loss, (loss, loss * 2, loss * 3)

    step = nn.value_and_grad(model, loss_fn)
    x = mx.arange(21.0).reshape(7, 3) / 10
    whole = accumulate(step, [(7, (model, x))])
    split = accumulate(step, [(4, (model, x[:4])), (3, (model, x[4:]))])
    for a, b in zip(tree_flatten(whole), tree_flatten(split), strict=True):
        assert mx.allclose(a[1], b[1], rtol=1e-4).item(), a[0]
