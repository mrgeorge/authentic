"""Compare a trained detector with a baseline on cached scores (runs/scores/, from authentic.eval.run).

    uv run python -m authentic.eval.compare --detector authentic-v1-j --out runs/reports/compare-v1-j.md

Both detectors are judged on the rows both scored.
- in-set: each detector's threshold flags 1% of that test set's humans at that length. 95% intervals on the
  difference resample source documents, so a human text and the AI texts made from it move together.
- fixed: each detector's threshold flags 1% of the validation humans at full length and is then left alone, as
  it would be when deployed. Needs both detectors' `trainset` scores.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from authentic import DOC_DISCLOSURE, EVAL_DIR
from authentic.eval import metrics as M
from authentic.eval.report import FPR, NO_ATTACK, _fmt, _table, collect
from authentic.eval.run import load_scores

TARGET = ("work_docs", "linkedin")
OTHERS = (
    "raid",
    "wild_2026",
    "multisocial_en",
    "social_mirrors",
    "aitdna",
    "wild_pre2023",
)
BUCKETS = ("50", "100", "200", "full")


def source(testset: str, doc_id: str) -> str:
    """What to resample together: in the target sets, a human document and every AI text made from it."""
    return doc_id.split(":", 2)[2] if testset in TARGET else doc_id


def paired_diff(
    y, a, b, clusters, n_boot: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """95% interval on TPR@1%(a) - TPR@1%(b), resampling clusters."""
    y, a, b = np.asarray(y), np.asarray(a), np.asarray(b)
    codes, names = pd.factorize(pd.Series(clusters))
    members = [np.flatnonzero(codes == c) for c in range(len(names))]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        i = np.concatenate(
            [members[c] for c in rng.integers(0, len(names), len(names))]
        )
        d = M.tpr_at_fpr(y[i], a[i], FPR) - M.tpr_at_fpr(y[i], b[i], FPR)
        if not np.isnan(d):
            out.append(d)
    if not out:
        return float("nan"), float("nan")
    lo, hi = np.quantile(out, [0.025, 0.975])
    return float(lo), float(hi)


def joined(testset: str, a: str, b: str) -> pd.DataFrame | None:
    """The test set with both detectors' P(AI) as columns `a` and `b`, on the rows both scored."""
    if not (EVAL_DIR / f"{testset}.parquet").exists():
        return None
    if any(load_scores(testset, d) is None for d in (a, b)):
        return None
    d, _, _ = collect(testset, detectors=list(dict.fromkeys([a, b])))
    d = d[d[f"_scored:{a}"] & d[f"_scored:{b}"]]
    return d.assign(a=d[f"{a}/p_ai"], b=d[f"{b}/p_ai"])


def slices(d: pd.DataFrame, testset: str):
    """(name, AI-row mask) pairs. Humans are always all the set's humans."""
    ai, clean = d.label == 1, d.attack.isin(NO_ATTACK)
    if testset not in TARGET:
        yield "AI, no attack", ai & clean
        return
    yield "all AI", ai
    yield "written by AI", ai & clean
    yield "polished by AI", ai & (d.attack == "ai_polish")
    for g in sorted(d.generator[ai].unique()):
        yield g, ai & (d.generator == g)


def in_set(testset: str, d: pd.DataFrame, a: str, b: str, boot: int) -> list[dict]:
    rows = []
    for bucket in BUCKETS:
        s = d[d.length_bucket == bucket]
        for name, mask in slices(s, testset):
            f = s[(s.label == 0) | mask]
            if f.label.nunique() < 2:
                continue
            ta, tb = (M.tpr_at_fpr(f.label, f[c], FPR) for c in "ab")
            r = {
                "test set": testset,
                "words": bucket,
                "slice": name,
                "n AI": int(mask.sum()),
                "n human": int((f.label == 0).sum()),
                f"{a} TPR@1%": _fmt(ta, pct=True),
                f"{b} TPR@1%": _fmt(tb, pct=True),
                "difference": _fmt(ta - tb, pct=True),
                f"{a} AUROC": _fmt(M.auroc(f.label, f.a)),
                f"{b} AUROC": _fmt(M.auroc(f.label, f.b)),
            }
            if boot and testset in TARGET:
                keys = [source(testset, i) for i in f.doc_id]
                lo, hi = paired_diff(f.label, f.a, f.b, keys, boot)
                if not np.isnan(lo):
                    r["95% interval"] = f"{100 * lo:+.1f} to {100 * hi:+.1f}"
            rows.append(r)
    return rows


def val_thresholds(a: str, b: str) -> tuple[float, float] | None:
    from authentic.data.trainset import OUT

    val = pd.read_parquet(OUT / "val.parquet", columns=["id", "label"])
    human = set(val.id[val.label == 0])
    out = []
    for det in (a, b):
        s = load_scores("trainset", det)
        if s is None:
            return None
        s = s[s.id.isin(human)]
        if len(s) < len(human):
            return None
        out.append(M.threshold_at_fpr(s.p_ai, FPR))
    return out[0], out[1]


def fixed(a: str, b: str) -> list[dict]:
    thresholds = val_thresholds(a, b)
    if thresholds is None:
        return []
    rows = []
    for ts in TARGET + OTHERS:
        if (d := joined(ts, a, b)) is None:
            continue
        for bucket in BUCKETS:
            s = d[d.length_bucket == bucket]
            if s.empty:
                continue
            groups = [("human", s.label == 0)] + list(slices(s, ts))[:3]
            for name, mask in groups:
                if not mask.any():
                    continue
                r = {
                    "test set": ts,
                    "words": bucket,
                    "flagged among": name,
                    "n": int(mask.sum()),
                }
                for det, col, t in zip((a, b), "ab", thresholds, strict=True):
                    r[det] = _fmt(M.rate_above(s[col][mask], t), pct=True)
                rows.append(r)
    return rows


def build(detector: str, baseline: str, fixed_baseline: str, boot: int) -> str:
    cols = ["test set", "words", "slice", "n AI", "n human", f"{detector} TPR@1%", f"{baseline} TPR@1%",
            "difference", "95% interval", f"{detector} AUROC", f"{baseline} AUROC"]  # fmt: skip
    md = [
        f"# `{detector}` against `{baseline}`",
        DOC_DISCLOSURE,
        "_Generated by `python -m authentic.eval.compare`. Cookie and consent boilerplate is excluded._",
        "## In-set thresholds",
        (
            "Percent of AI texts caught when 1% of the same set's humans, at the same length, are flagged. "
            "The difference is in percentage points."
        ),
    ]
    for ts in TARGET + OTHERS:
        if (d := joined(ts, detector, baseline)) is None:
            continue
        if rows := in_set(ts, d, detector, baseline, boot):
            md += [f"### {ts}", _table(rows, cols)]
    md += [
        "## One fixed threshold",
        (
            f"Percent flagged when each detector's threshold is set once, at 1% of the validation humans at full "
            f"length. The baseline here is `{fixed_baseline}`, the build that scored the validation set. "
            f"For human rows lower is better."
        ),
    ]
    rows = fixed(detector, fixed_baseline)
    md.append(
        _table(
            rows, ["test set", "words", "flagged among", "n", detector, fixed_baseline]
        )
        if rows
        else "_Validation scores missing._"
    )
    return "\n\n".join(md) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--detector", required=True)
    p.add_argument("--baseline", default="greyscope-v2-qwen35-4b")
    p.add_argument("--fixed-baseline", default="greyscope-v2-mlx4")
    p.add_argument(
        "--boot", type=int, default=1000, help="bootstrap rounds; 0 skips the intervals"
    )
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    md = build(args.detector, args.baseline, args.fixed_baseline, args.boot)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md)
        print(f"wrote {args.out}")
    else:
        print(md)


if __name__ == "__main__":
    main()
