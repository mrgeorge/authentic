import numpy as np
import pandas as pd
import pytest

from authentic.model.sampling import ByKind, ByLabel, Mixed


def _rows():
    # "email" is mostly human and "page" mostly AI, so kind alone would predict the label.
    return pd.DataFrame(
        {
            "label": [0] * 100 + [1] * 100,
            "kind": ["email"] * 70
            + ["page"] * 20
            + ["post"] * 10
            + ["email"] * 20
            + ["page"] * 70
            + ["post"] * 10,
        }
    )


def _draws(sampler, n=2000):
    rng = np.random.default_rng(0)
    idx = np.array([sampler.draw(rng, 8) for _ in range(n)])
    return _rows().iloc[idx.ravel()], idx


def test_batches_are_half_human():
    for sampler in (ByLabel(_rows()), ByKind(_rows())):
        _, idx = _draws(sampler, 200)
        assert ((idx < 100).sum(1) == 4).all()


def test_by_kind_matches_the_mix_across_labels():
    rows, _ = _draws(ByKind(_rows(), {"post": 0.25}))
    mix = pd.crosstab(rows.label, rows.kind, normalize="index")
    assert np.allclose(mix.loc[0], mix.loc[1], atol=0.03)
    assert np.allclose(mix["post"], 0.25, atol=0.02)


def test_by_kind_rejects_bad_shares():
    for shares in ({"nope": 0.2}, {"post": 1.0}):
        with pytest.raises(ValueError):
            ByKind(_rows(), shares)


def test_mixed_pools_say_nothing_about_the_label():
    rows = _rows()
    sampler = Mixed(ByLabel(rows), ByKind(rows), len(rows), 0.3)
    rng = np.random.default_rng(0)
    idx = np.array([sampler.draw(rng, 8) for _ in range(3000)])
    second, ai = idx >= len(rows), (idx % len(rows)) >= 100
    assert (ai.sum(1) == 4).all()
    assert np.array_equal((second & ai).sum(1), (second & ~ai).sum(1))
    assert abs(second.mean() - 0.3) < 0.02


def _old_by_kind_draw(s, rng, batch):
    """ByKind.draw as it was when v1-b and v1-c trained, to check that their draws still replay."""
    sizes = (batch // 2, batch - batch // 2)
    return np.array(
        [
            rng.choice(s.pools[y][k])
            for y, n in enumerate(sizes)
            for k in rng.choice(len(s.kinds), n, p=s.p)
        ]
    )


def test_default_draws_replay_earlier_runs():
    s = ByKind(_rows(), {"post": 0.25})
    a, b = np.random.default_rng(3), np.random.default_rng(3)
    for _ in range(50):
        assert (s.draw(a, 8) == _old_by_kind_draw(s, b, 8)).all()


@pytest.mark.parametrize(
    "make", [lambda r: ByLabel(r, replace=False), lambda r: ByKind(r, replace=False)]
)
def test_without_replacement_uses_every_row_before_repeating(make):
    rows = _rows()
    s = make(rows)
    rng = np.random.default_rng(0)
    seen = {}
    for _ in range(400):
        for i in s.draw(rng, 8):
            pool = (
                (rows.label[i],)
                if isinstance(s, ByLabel)
                else (rows.label[i], rows.kind[i])
            )
            seen.setdefault(pool, []).append(int(i))
    for pool, got in seen.items():
        size = len(set(got))
        # every full pass over a pool holds each of its rows exactly once
        for k in range(0, len(got) - size + 1, size):
            assert sorted(got[k : k + size]) == sorted(set(got)), pool


def test_without_replacement_keeps_the_kind_mix():
    rows = _rows()
    a, _ = _draws(ByKind(rows, {"post": 0.25}), 3000)
    b, _ = _draws(ByKind(rows, {"post": 0.25}, replace=False), 3000)
    for y in (0, 1):
        pa = a[a.label == y].kind.value_counts(normalize=True)
        pb = b[b.label == y].kind.value_counts(normalize=True)
        assert (pa - pb).abs().max() < 0.02


def test_make_sampler_reads_the_config():
    from authentic.model.train import make_sampler

    rows = _rows()
    cfg = {"sample": "kind", "linkedin_share": None, "external": 0.3}
    with_ = make_sampler(cfg, rows, rows)
    without = make_sampler(cfg | {"without_replacement": True}, rows, rows)
    assert with_.first.cycles is None and with_.second.cycles is None
    assert without.first.cycles is not None and without.second.cycles is not None
    assert make_sampler({"sample": "label"}, rows).cycles is None
