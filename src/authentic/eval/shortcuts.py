"""Can the label be read without reading the words? Run this before training on any new data version.

    uv run python -m authentic.eval.shortcuts              # data/train
    uv run python -m authentic.eval.shortcuts --external   # each source of data/external

Trains linear probes that see only formatting on data/train/train.parquet and scores them on validation, for
raw text and for the canonical form the detector sees:
- layout: whitespace only, with every word replaced by "x";
- skeleton: punctuation, case, digits and spacing, with every word replaced by w, W or 0;
- edges: the skeleton of the first and last eight words (titles, openers, how a text ends).

Each probe is also fitted and scored inside each document kind, and the worst kind reported: kinds with
opposite tells cancel out in the pooled number. A layout probe far from 0.5 AUROC, or any probe near the
detector's own numbers, means the detector can win without detecting anything. These are diagnostics, never part of the product.

The probes only see what normalization leaves, so they can't tell whether normalization itself read the layout
(canon-1 strips a title only if it has its own line). `layout_sensitivity` can: it reports, per class, the share of
texts whose normalized form changes when the same words are joined on one line. Only zero is layout-invariant.
"""

from __future__ import annotations

import re

import numpy as np

from authentic.data.canonical import NORMALIZERS, canonical2
from authentic.eval import metrics as M

_CAP = re.compile(r"[A-Z][^\W\d_]*")
_LOW = re.compile(r"[^\W\d_A-Z][^\W\d_]*")
_NUM = re.compile(r"\d+")
_WORD = re.compile(r"\S+")


def first_words(text: str, n: int) -> str:
    for i, m in enumerate(_WORD.finditer(text)):
        if i == n - 1:
            return text[: m.end()]
    return text


def layout(text: str) -> str:
    return _WORD.sub("x", first_words(text, 150))


def skeleton(text: str) -> str:
    return _NUM.sub("0", _LOW.sub("w", _CAP.sub("W", first_words(text, 150))))


def edges(text: str) -> str:
    words = text.split()
    return f"^{skeleton(' '.join(words[:8]))} | {skeleton(' '.join(words[-8:]))}$"


PROBES = {"layout": layout, "skeleton": skeleton, "edges": edges}


def probe(train_texts, train_y, test_texts, test_y, view) -> tuple[float, float]:
    """(AUROC, TPR at 1% FPR) of a linear probe that only sees `view` of each text."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    v = TfidfVectorizer(
        analyzer="char",
        ngram_range=(1, 5),
        min_df=2,
        max_features=100_000,
        sublinear_tf=True,
        lowercase=False,
        dtype=np.float32,
    )
    x = v.fit_transform([view(t) for t in train_texts])
    m = LogisticRegression(C=4, max_iter=500, class_weight="balanced").fit(x, train_y)
    s = m.decision_function(v.transform([view(t) for t in test_texts]))
    return M.auroc(test_y, s), M.tpr_at_fpr(test_y, s, 0.01)


def layout_sensitivity(texts, y, normalize) -> dict[int, float]:
    """Per label, the share of texts that normalize differently once all whitespace is single spaces."""
    moved = np.array([normalize(t) != normalize(" ".join(t.split())) for t in texts])
    y = np.asarray(y)
    return {int(label): float(moved[y == label].mean()) for label in np.unique(y)}


# A source of data/external fails above these AUROCs (two-fold, inside the source, on canon-2 text).
LIMITS = {"layout": 0.55, "skeleton": 0.95, "edges": 0.90}


def audit_external() -> None:
    import pandas as pd

    from authentic.data.external import OUT

    d = pd.read_parquet(OUT / "train.parquet")
    texts, y = [canonical2(t) for t in d.text], d.label.to_numpy()
    fold = np.array([int(i[-4:], 16) % 2 for i in d.id])
    print(f"{'source':<22}{'pairs':>7}" + "".join(f"{p:>10}" for p in PROBES))
    for kind in sorted(set(d.kind)):
        idx = np.flatnonzero(d.kind == kind)
        a, b = idx[fold[idx] == 0], idx[fold[idx] == 1]
        cells, failed = "", False
        for name, view in PROBES.items():
            both = [
                probe([texts[i] for i in p], y[p], [texts[i] for i in q], y[q], view)[0]
                for p, q in ((a, b), (b, a))
            ]
            cells += f"{np.mean(both):>10.3f}"
            failed |= np.mean(both) > LIMITS[name]
        verdict = "  FAIL" if failed else ""
        print(f"{kind:<22}{int(y[idx].sum()):>7}{cells}{verdict}", flush=True)


def main() -> None:
    import argparse

    import pandas as pd

    from authentic.data.trainset import OUT

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--external", action="store_true", help="audit each source of data/external"
    )
    if ap.parse_args().external:
        return audit_external()
    train, val = (pd.read_parquet(OUT / f"{s}.parquet") for s in ("train", "val"))
    print(f"{'text':<10}{'probe':<11}{'AUROC':>7}{'TPR@1%':>9}{'worst kind':>12}")
    for norm, fn in NORMALIZERS.items():
        a, b = ([fn(t) for t in d.text] for d in (train, val))
        for name, view in PROBES.items():
            auc, tpr = probe(a, train.label, b, val.label, view)
            worst, where = 0.5, "-"
            for kind in sorted(set(val.kind)):
                i, j = (np.flatnonzero(d.kind == kind) for d in (train, val))
                yi, yj = train.label.to_numpy()[i], val.label.to_numpy()[j]
                if len(set(yi)) < 2 or len(set(yj)) < 2:
                    continue
                k_auc, _ = probe([a[k] for k in i], yi, [b[k] for k in j], yj, view)
                if k_auc > worst:
                    worst, where = k_auc, kind
            print(
                f"{norm:<10}{name:<11}{auc:>7.3f}{100 * tpr:>8.1f}%{worst:>12.3f}  {where}",
                flush=True,
            )
        moved = layout_sensitivity(val.text, val.label, fn)
        print(
            f"{norm:<10}changes when joined on one line: "
            f"human {100 * moved[0]:.1f}%, AI {100 * moved[1]:.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
