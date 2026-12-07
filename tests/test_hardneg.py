"""Hard-negative sampling (`authentic.model.sampling.HardNegatives`)."""

import numpy as np
import pandas as pd
import pytest

from authentic.model.sampling import ByKind, HardNegatives


def _frame():
    kinds = ["email", "page"] * 50
    return pd.DataFrame({"label": [0] * 100 + [1] * 100, "kind": kinds + kinds})


def test_swaps_keep_labels_and_kinds_and_come_from_the_hard_set():
    rows = _frame()
    label, kind = rows.label.to_numpy(), rows.kind.to_numpy()
    hard = np.array([0, 2, 4])  # three human emails
    s = HardNegatives(ByKind(rows, replace=False), label, kind, hard, 0.5)
    rng = np.random.default_rng(0)
    swapped = 0
    for _ in range(200):
        a = s.draw(rng, 8)
        assert (label[a] == np.array([0] * 4 + [1] * 4)).all()
        assert set(kind[a]) <= {"email", "page"}
        swapped += np.isin(a[:4], hard).sum()
        assert not np.isin(a[4:], hard).any()
        assert all(kind[r] == "email" for r in a[:4] if r in hard)
    # about half of the ~400 human email draws
    assert 120 < swapped < 280


def test_kinds_without_hard_negatives_are_never_swapped():
    rows = _frame()
    label, kind = rows.label.to_numpy(), rows.kind.to_numpy()
    s = HardNegatives(ByKind(rows), label, kind, np.array([0]), 0.9)
    rng = np.random.default_rng(1)
    for _ in range(50):
        a = s.draw(rng, 8)
        pages = [r for r in a[:4] if kind[r] == "page"]
        assert 0 not in pages


def test_rejects_ai_rows_as_hard_negatives():
    rows = _frame()
    with pytest.raises(ValueError):
        HardNegatives(
            ByKind(rows),
            rows.label.to_numpy(),
            rows.kind.to_numpy(),
            np.array([150]),
            0.2,
        )
