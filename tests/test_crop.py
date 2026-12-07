import numpy as np

from authentic.model.train import crop


def test_jitter_only_trims_up_to_its_share():
    words = [f"w{i}" for i in range(60)]
    text, rng = " ".join(words), np.random.default_rng(0)
    assert crop(text, rng) == text
    got = [crop(text, rng, jitter=0.2).split(" ") for _ in range(300)]
    assert min(map(len, got)) >= 48
    assert any(g[0] != words[0] for g in got)
    assert any(g[-1] != words[-1] for g in got)
