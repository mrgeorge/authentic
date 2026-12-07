"""Which training rows go into each batch: always half human and half AI.

By default rows are drawn with replacement. With `replace=False` each pool (a label, or a label and kind) is
read in a shuffled order and reshuffled once used up, so no row repeats before every row of its pool has been
drawn. The mix of labels and kinds is the same either way.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class Cycle:
    """A pool read in shuffled order, reshuffled each time it is used up."""

    def __init__(self, rows: np.ndarray):
        if not len(rows):
            raise ValueError("empty pool")
        self.rows, self.order, self.pos = rows, rows[:0], 0

    def take(self, rng: np.random.Generator, n: int = 1) -> np.ndarray:
        out = []
        for _ in range(n):
            if self.pos == len(self.order):
                self.order, self.pos = rng.permutation(self.rows), 0
            out.append(self.order[self.pos])
            self.pos += 1
        return np.array(out, dtype=self.rows.dtype)


class ByLabel:
    """Uniform within each label (v1-a)."""

    def __init__(self, rows: pd.DataFrame, replace: bool = True):
        self.pools = [np.flatnonzero(rows.label == y) for y in (0, 1)]
        self.cycles = None if replace else [Cycle(p) for p in self.pools]

    def draw(self, rng: np.random.Generator, batch: int) -> np.ndarray:
        sizes = (batch // 2, batch - batch // 2)
        if self.cycles is not None:
            return np.concatenate(
                [c.take(rng, n) for c, n in zip(self.cycles, sizes, strict=True)]
            )
        return np.concatenate(
            [rng.choice(p, n) for p, n in zip(self.pools, sizes, strict=True)]
        )


class ByKind:
    """The same mix of document kinds under both labels, so that a kind says nothing about the label.

    `shares` fixes some kinds' share of each label (to oversample a target domain); the others split the rest
    in proportion to their average share across the two labels.
    """

    def __init__(
        self,
        rows: pd.DataFrame,
        shares: dict[str, float] | None = None,
        replace: bool = True,
    ):
        label, kind = rows.label.to_numpy(), rows.kind.to_numpy()
        self.kinds = sorted(set(kind[label == 0]) & set(kind[label == 1]))
        shares = shares or {}
        if unknown := set(shares) - set(self.kinds):
            raise ValueError(f"no such kinds under both labels: {sorted(unknown)}")
        rest = 1 - sum(shares.values())
        if rest <= 0:
            raise ValueError("fixed kind shares must sum to less than 1")
        self.pools = [
            [np.flatnonzero((label == y) & (kind == k)) for k in self.kinds]
            for y in (0, 1)
        ]
        totals = [sum(map(len, ps)) for ps in self.pools]
        base = np.array(
            [
                0.0
                if k in shares
                else sum(len(self.pools[y][i]) / totals[y] for y in (0, 1))
                for i, k in enumerate(self.kinds)
            ]
        )
        self.p = base / base.sum() * rest
        for k, v in shares.items():
            self.p[self.kinds.index(k)] = v
        self.cycles = None if replace else [[Cycle(p) for p in ps] for ps in self.pools]

    def draw(self, rng: np.random.Generator, batch: int) -> np.ndarray:
        sizes = (batch // 2, batch - batch // 2)
        if self.cycles is not None:
            return np.array(
                [
                    self.cycles[y][k].take(rng)[0]
                    for y, n in enumerate(sizes)
                    for k in rng.choice(len(self.kinds), n, p=self.p)
                ]
            )
        return np.array(
            [
                rng.choice(self.pools[y][k])
                for y, n in enumerate(sizes)
                for k in rng.choice(len(self.kinds), n, p=self.p)
            ]
        )


class Mixed:
    """Two pools in one batch, human and AI in step, so which pool a row comes from says nothing about its label.

    Each batch's human-AI pairs come from `second` with probability `share`, else from `first`. `offset` is added
    to `second`'s row numbers (its rows follow `first`'s in the training frame).
    """

    def __init__(self, first, second, offset: int, share: float):
        if not 0 < share < 1:
            raise ValueError("share must be between 0 and 1")
        self.first, self.second, self.offset, self.share = first, second, offset, share

    def draw(self, rng: np.random.Generator, batch: int) -> np.ndarray:
        if batch % 2:
            raise ValueError("mixed batches need an even size")
        k = int(rng.binomial(batch // 2, self.share))
        parts = []
        if k < batch // 2:
            parts.append(self.first.draw(rng, batch - 2 * k))
        if k:
            parts.append(self.second.draw(rng, 2 * k) + self.offset)
        return np.concatenate(parts)


class HardNegatives:
    """Hard-negative mining (`authentic.data.hardneg`): each human row a batch draws is swapped, with probability
    `share`, for a hard negative of the same kind, read in shuffled order. A kind with no hard negatives keeps
    its draws, so the human side's mix of kinds, and the batch's labels, are unchanged.

    `label` and `kind` cover every row of the training frame; `hard` holds the hard negatives' row numbers in it.
    """

    def __init__(
        self, base, label: np.ndarray, kind: np.ndarray, hard: np.ndarray, share: float
    ):
        if not 0 < share < 1:
            raise ValueError("share must be between 0 and 1")
        if (label[hard] != 0).any():
            raise ValueError("hard negatives must be human rows")
        self.base, self.label, self.kind, self.share = base, label, kind, share
        self.cycles = {k: Cycle(hard[kind[hard] == k]) for k in np.unique(kind[hard])}

    def draw(self, rng: np.random.Generator, batch: int) -> np.ndarray:
        rows = self.base.draw(rng, batch)
        for i, r in enumerate(rows):
            cycle = self.cycles.get(self.kind[r]) if self.label[r] == 0 else None
            if cycle is not None and rng.random() < self.share:
                rows[i] = cycle.take(rng)[0]
        return rows
