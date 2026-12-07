"""v1-j (or another run) on the test sets added on 2026-12-04, at its validation operating points. Uses no GPU.

    uv run python -m authentic.eval.newsets [--run v1-j] [--out runs/reports/newsets-v1-j.md]

Thresholds flag 1% of validation humans: at full length, max over 512-token windows (`authentic.server.thresholds`,
or the run's validation scores), and at 100 words, the first 100 words (`authentic.eval.val100`). Rates come
with exact 95% intervals (Clopper-Pearson). The humanized drop is paired by source document (bootstrap).
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import beta

from authentic import DATA_DIR, DOC_DISCLOSURE, EVAL_DIR, RUNS_DIR
from authentic.eval import metrics as M

FPR = 0.01


def thresholds(run: str) -> dict[str, float]:
    from authentic.server.thresholds import THRESHOLDS

    val = pd.read_parquet(DATA_DIR / "train" / "val.parquet", columns=["id", "label"])
    w100 = val.merge(
        pd.read_parquet(RUNS_DIR / "reports" / "post" / f"val100-{run}.parquet"),
        on="id",
    )
    full = RUNS_DIR / "scores" / "trainset" / f"authentic-{run}-win.parquet"
    if full.exists():
        f = val.merge(pd.read_parquet(full), on="id")
        t_full = M.threshold_at_fpr(f.p_ai[f.label == 0], FPR)
    else:
        t_full = THRESHOLDS[run].threshold
    return {"full": t_full, "100": M.threshold_at_fpr(w100.p_ai[w100.label == 0], FPR)}


def scored(name: str, run: str) -> pd.DataFrame:
    d = pd.read_parquet(EVAL_DIR / f"{name}.parquet")
    s = pd.read_parquet(
        RUNS_DIR / "scores" / name / f"authentic-{run}-win.parquet",
        columns=["id", "p_ai"],
    )
    d = d[d.length_bucket.isin(["full", "100"]) & ~d.boilerplate].merge(s, on="id")
    return d


def rate(k: int, n: int) -> str:
    if n == 0:
        return "–"
    lo = beta.ppf(0.025, k, n - k + 1) if k else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return f"{100 * k / n:.2f}% ({k}/{n}; {100 * lo:.2f}–{100 * hi:.2f})"


def flag_table(d: pd.DataFrame, t: dict, by: str, label: int) -> str:
    rows = ["| " + by + " | words | flagged |", "|---|---|---|"]
    sub = d[d.label == label]
    for (g, lb), x in sub.groupby([by, "length_bucket"], sort=True):
        k = int((x.p_ai > t[lb]).sum())
        rows.append(f"| {g} | {lb} | {rate(k, len(x))} |")
    return "\n".join(rows)


def in_set(d: pd.DataFrame, by: str) -> str:
    rows = [f"| {by} | words | n AI | TPR@1% in set | AUROC |", "|---|---|---|---|---|"]
    for lb in ("full", "100"):
        x = d[d.length_bucket == lb]
        h = x[x.label == 0]
        for g, a in x[x.label == 1].groupby(by, sort=True):
            y = np.r_[np.zeros(len(h)), np.ones(len(a))]
            s = np.r_[h.p_ai, a.p_ai]
            rows.append(
                f"| {g} | {lb} | {len(a)} | {100 * M.tpr_at_fpr(y, s, FPR):.1f} | {M.auroc(y, s):.3f} |"
            )
    return "\n".join(rows)


def by_bins(d: pd.DataFrame, t: dict, col: str, edges: list[float], label: int) -> str:
    """Flag rate by bins of a numeric column, e.g. document length or the share of AI characters."""
    return flag_table(
        d.assign(**{col: pd.cut(d[col], edges).astype(str)}), t, col, label
    )


def opai_shares(d: pd.DataFrame) -> pd.DataFrame:
    """Attach OpAI-Bench's own AI-character share from the raw files (not kept in the test set)."""
    import glob

    raw = pd.concat(
        pd.read_parquet(f, columns=["record_id", "ai_char_ratio"])
        for f in sorted(
            glob.glob(str(DATA_DIR / "raw" / "opai_bench" / "test" / "*.parquet"))
        )
    ).drop_duplicates("record_id")
    return d.assign(record_id=d.doc_id.str.removeprefix("opai:")).merge(
        raw, on="record_id"
    )


def humanized_drop(d: pd.DataFrame, t: dict, boot: int = 2000) -> str:
    rows = [
        "| rewriter | words | sources caught | rewrites caught | drop, points (95% interval) |",
        "|---|---|---|---|---|",
    ]
    src = d[d.attack == "none"].assign(source_id=lambda x: x.doc_id)
    rw = d[d.attack == "humanized"].copy()
    rw["source_id"] = rw.doc_id.str.split(":", n=2).str[2]
    rng = np.random.default_rng(0)
    for (h, lb), r in rw.groupby(["decoding", "length_bucket"], sort=True):
        m = r.merge(
            src[src.length_bucket == lb][["source_id", "p_ai"]],
            on="source_id",
            suffixes=("", "_src"),
        )
        a, b = (m.p_ai_src > t[lb]).to_numpy(float), (m.p_ai > t[lb]).to_numpy(float)
        diff = a - b
        boots = [
            diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(boot)
        ]
        lo, hi = np.quantile(boots, [0.025, 0.975])
        rows.append(
            f"| {h} | {lb} | {100 * a.mean():.1f} | {100 * b.mean():.1f} | "
            f"{100 * diff.mean():.1f} ({100 * lo:.1f} to {100 * hi:.1f}) |"
        )
    return "\n".join(rows)


def report(run: str) -> str:
    t = thresholds(run)
    out = [
        f"# {run} on the test sets added on 2026-12-04",
        "",
        DOC_DISCLOSURE,
        "",
        (
            f"Validation thresholds (1% of validation humans): full length {t['full']:.4f}, 100 words {t['100']:.4f}. "
            "Rates are at these thresholds, with exact 95% intervals."
        ),
    ]
    sections = {
        "humanized": lambda d: "\n\n".join(
            [
                humanized_drop(d, t),
                in_set(
                    d[(d.label == 0) | (d.attack == "humanized")].assign(
                        rewriter=d.decoding
                    ),
                    "rewriter",
                ),
            ]
        ),
        "learner_english": lambda d: "\n\n".join(
            [
                flag_table(d, t, "domain", 0),
                by_bins(
                    d[d.length_bucket == "full"],
                    t,
                    "n_words",
                    [0, 100, 150, 200, 300, 500, 10_000],
                    0,
                ),
                flag_table(d, t, "domain", 1),
            ]
        ),
        "fineweb_2020": lambda d: flag_table(d.assign(all="all"), t, "all", 0),
        "gede": lambda d: "\n\n".join(
            [
                flag_table(d, t, "domain", 0),
                flag_table(d, t, "attack", 1),
                in_set(d, "attack"),
            ]
        ),
        "opai_bench": lambda d: "\n\n".join(
            [
                flag_table(d, t, "domain", 0),
                flag_table(d, t, "attack", 1),
                flag_table(d[d.label == 1], t, "decoding", 1),
                by_bins(
                    opai_shares(d),
                    t,
                    "ai_char_ratio",
                    [0, 0.1, 0.25, 0.5, 0.75, 1.0],
                    1,
                ),
                flag_table(d, t, "generator", 1),
                in_set(d, "decoding"),
            ]
        ),
    }
    for name, fn in sections.items():
        p = RUNS_DIR / "scores" / name / f"authentic-{run}-win.parquet"
        out += ["", f"## {name}", ""]
        out.append(fn(scored(name, run)) if p.exists() else "_Not scored yet._")
    return "\n".join(out) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", default="v1-j")
    p.add_argument("--out")
    args = p.parse_args()
    r = report(args.run)
    print(r)
    if args.out:
        with open(args.out, "w") as f:
            f.write(r)


if __name__ == "__main__":
    main()
