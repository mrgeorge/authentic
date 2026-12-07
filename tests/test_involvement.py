import math

import mlx.core as mx
import numpy as np
import pandas as pd
import pytest
from mlx import nn
from mlx.utils import tree_flatten

from authentic.eval.metrics import regression
from authentic.model import train


def _rows():
    return pd.DataFrame(
        {
            "label": [0, 1, 1, 1, 0],
            "workflow": ["human", "brief", "polish", "polish", "human"],
            "change": [None, None, 0.2, 0.7, None],
        }
    )


def _targets(rows):
    label, inv, edited, _ = train.doc_targets(rows)
    return mx.array(label), mx.array(inv), mx.array(edited)


def test_targets_mark_only_polish_as_edited():
    _, inv, edited, tok = train.doc_targets(_rows())
    assert edited.tolist() == [0, 0, 1, 1, 0]
    assert inv.tolist() == pytest.approx([0, 1, 0.2, 0.7, 0])
    assert tok.tolist() == [0, 2, train.IGNORE, train.IGNORE, 0]


def test_single_output_is_bce_on_the_soft_target():
    label, inv, edited = _targets(_rows())
    z = mx.array([-2.0, 1.0, 0.5, -0.3, 0.1])
    want = nn.losses.binary_cross_entropy(z, inv, with_logits=True).mean()
    got = train.involvement_loss(z[:, None], label, inv, edited)
    assert got.item() == pytest.approx(want.item())


def test_each_part_learns_only_from_its_rows():
    label, inv, edited = _targets(_rows())
    grad = mx.grad(lambda z: train.involvement_loss(z, label, inv, edited))(
        mx.ones((5, 2))
    )
    assert (np.array(grad)[:, 0] != 0).tolist() == [False, True, True, True, False]
    assert (np.array(grad)[:, 1] != 0).tolist() == [False, False, True, True, False]


def test_document_and_first_part_are_cross_entropy_on_kind():
    label, _, edited = _targets(_rows())
    d, e = mx.array([0.3, -1.0, 2.0, 0.1, -0.4]), mx.array([0.2, 0.9, -0.5, 1.5, 3.0])
    bce = nn.losses.binary_cross_entropy
    first = label * bce(e, edited, with_logits=True, reduction="none")
    got = (bce(d, label, with_logits=True, reduction="none") + first).mean().item()
    pa, pe = np.array(mx.sigmoid(d)), np.array(mx.sigmoid(e))
    kind = [1 - pa[0], pa[1] * (1 - pe[1]), pa[2] * pe[2], pa[3] * pe[3], 1 - pa[4]]
    assert got == pytest.approx(-np.log(kind).mean(), rel=1e-5)


def test_two_parts_add_up_across_micro_batches():
    label, inv, edited = _targets(_rows())
    z = mx.array([[0.1, 0.2], [1.0, -1.0], [0.3, 0.8], [-2.0, 1.2], [0.0, 0.5]])
    f = train.involvement_loss
    whole = f(z, label, inv, edited).item()
    a = f(z[:2], label[:2], inv[:2], edited[:2]).item()
    b = f(z[2:], label[2:], inv[2:], edited[2:]).item()
    assert whole == pytest.approx(0.4 * a + 0.6 * b, rel=1e-5)
    assert (
        f(z[:1], label[:1], inv[:1], edited[:1]).item() == 0
    )  # no AI rows: no loss, no NaN


def test_scores_compose_kind_and_extent():
    big = 30.0
    extent = math.log(0.25 / 0.75)
    s = train.document_scores(
        mx.array([-big, big, big]),
        mx.array([[big, big], [-big, extent], [big, extent]]),
    )
    assert np.array(s["involvement"]).tolist() == pytest.approx([0, 1, 0.25], abs=1e-5)
    assert np.array(s["p_edited"]).tolist() == pytest.approx([0, 0, 1], abs=1e-5)
    assert set(train.document_scores(mx.zeros(2), mx.zeros((2, 1)))) == {
        "p_ai",
        "involvement",
    }


def test_token_loss_skips_padding_and_polish():
    label, inv, edited = mx.ones(2), mx.ones(2), mx.array([0.0, 1.0])
    x, n, cls = (
        mx.zeros((2, 4), dtype=mx.int32),
        mx.array([3, 4]),
        mx.array([2, train.IGNORE]),
    )

    def token_loss(logits):
        model = lambda *_: (mx.zeros(2), mx.zeros((2, 1)), logits)
        return train.loss_fn(model, x, n, label, inv, edited, cls, 0.5, 0.5)[1][2]

    grad = np.abs(np.array(mx.grad(token_loss)(mx.zeros((2, 4, 3))))).sum(-1)
    assert (grad > 0).tolist() == [[True, True, True, False], [False] * 4]


class _Text(nn.Module):
    """Shaped like mlx_lm's Qwen3.5 text model: embeddings, no decoder layers, a final norm."""

    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(50, 8)
        self.layers = []
        self.norm = nn.Identity()


class _Lang(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _Text()


class _LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = _Lang()


class _Tok:
    def encode(self, text):
        return [1 + len(w) % 40 for w in text.split()]


@pytest.mark.parametrize("head", train.INVOLVEMENT)
def test_a_head_trains_evaluates_and_reloads(head):
    model = train.Detector(_LM(), 8, token_hidden=4, involvement=head)
    rows = pd.concat([_rows()] * 30, ignore_index=True)
    rows["text"] = [
        " ".join(["word" * (i % 3 + 1)] * (i % 7 + 2)) for i in range(len(rows))
    ]
    rows["kind"], rows["generator"] = "doc", "some-model"
    tok = _Tok()
    x, n = train.encode(tok, rows.text[:5].tolist())
    part = [mx.array(a[:5]) for a in train.doc_targets(rows)]
    step = nn.value_and_grad(model, train.loss_fn)
    loss, _, grads = train.accumulate(step, [(5, (model, x, n, *part, 0.5, 0.5))])
    assert math.isfinite(loss.item())
    assert mx.abs(grads["doc"]["weight"]).sum().item() > 0

    m, scores, _ = train.evaluate(model, tok, rows, None)
    assert {"inv/mae", "inv/polish/mae", "inv/polish/r2", "inv/polish/spearman"} <= set(
        m
    )
    assert ("edit_extent" in scores) == (head == "two-part")

    again = train.Detector(_LM(), 8, token_hidden=4, involvement=head)
    train.load_trainable(again, dict(tree_flatten(model.trainable_parameters())))
    got = train.predict_heads(again, tok, rows.text.tolist())
    for k, v in scores.items():
        assert got[k] == pytest.approx(v, abs=1e-6), k


def test_regression():
    y = [0.1, 0.4, 0.9]
    assert regression(y, y) == pytest.approx({"mae": 0, "r2": 1, "spearman": 1})
    assert regression(y, [0.2, 0.5, 1.0])["mae"] == pytest.approx(0.1)
    assert math.isnan(regression([1, 1], [0.5, 0.6])["r2"])


def test_badge_targets_follow_the_ai_share():
    label = np.array([0, 1, 1, 1, 1, 1], np.float32)
    inv = np.array([0, 1, 0.9, 0.35, 0.1, 0.6], np.float32)
    wf = np.array(["human", "brief", "polish", "polish", "polish", "splice"])
    badge, w = train.badge_targets(label, inv, wf)
    assert badge.tolist() == [0, 1, 1, 0, 0, 1]
    assert w.tolist() == [1, 1, 1, 0, 1, 1]  # the 0.2-0.5 band carries no document loss


def test_zero_weight_rows_leave_the_document_loss_unchanged():
    model = train.Detector(_LM(), 8, token_hidden=4)
    rows = _rows().assign(
        text=[
            "a short human note",
            "words from a brief",
            "a polished draft here",
            "x",
            "y",
        ]
    )
    tok = _Tok()
    x, n = train.encode(tok, rows.text[:3].tolist())
    label, inv, edited, tgt = (mx.array(a[:3]) for a in train.doc_targets(rows))
    _, (l_all, _, _) = train.loss_fn(model, x, n, label, inv, edited, tgt, 0.5, 0.5)
    w = mx.array([1.0, 1.0, 0.0])
    _, (l_w, _, _) = train.loss_fn(
        model, x, n, label, inv, edited, tgt, 0.5, 0.5, None, w
    )
    _, (l_two, _, _) = train.loss_fn(
        model, x[:2], n[:2], label[:2], inv[:2], edited[:2], tgt[:2], 0.5, 0.5
    )
    assert abs(l_w.item() - l_two.item()) < 1e-5
    assert abs(l_all.item() - l_w.item()) > 1e-6
