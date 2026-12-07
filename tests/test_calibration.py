import numpy as np

from authentic.model import calibration as C


def _scores(rng, n, shift=2.0):
    y = rng.integers(0, 2, n)
    z = rng.normal(size=n) + shift * (2 * y - 1) / 2
    return y, z


def test_temperature_recovers_overconfidence():
    rng = np.random.default_rng(0)
    y, z = _scores(rng, 20000)
    # For unit-variance classes 2 apart the true log odds are 2z; these are three times too confident.
    p = 1 / (1 + np.exp(-6 * z))
    t = C.fit_temperature(y, p)
    assert abs(t - 3) < 0.15
    assert (np.argsort(C.apply_temperature(p[:50], t)) == np.argsort(p[:50])).all()


def test_bands_keep_both_error_rates():
    rng = np.random.default_rng(0)
    fp, fn = [], []
    for _ in range(300):
        y, z = _scores(rng, 2000)
        b = C.Bands.fit(y, z)
        y2, z2 = _scores(rng, 2000)
        fp.append((z2[y2 == 0] > b.ai_above).mean())
        fn.append((z2[y2 == 1] < b.human_below).mean())
    assert np.mean(fp) <= 0.0105
    assert np.mean(fn) <= 0.0515


def test_clean_separation_still_gives_disjoint_bands():
    y = np.repeat([0, 1], 500)
    b = C.Bands.fit(y, y + np.linspace(0, 0.1, 1000))
    assert b.human_below <= b.ai_above
    assert (b.decide(0.0), b.decide(1.2)) == (C.HUMAN, C.AI)


def test_too_few_humans_never_flags():
    assert C.upper_threshold(np.arange(50), 0.01) == float("inf")


def test_below_shortest_bucket_abstains():
    y = np.repeat([0, 1], 500)
    lb = C.LengthBands.fit({75: (y, y * 1.0), 200: (y, y * 1.0)})
    assert lb.decide(5.0, 74) == C.UNSURE
    assert lb.decide(5.0, 75) == C.AI
