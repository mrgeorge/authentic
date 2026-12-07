"""A run's calibration bands on the test sets: how often each set's humans and AI texts land in each band.

    uv run python -m authentic.eval.test_bands --calibration runs/models/v1-f/calibration.json --scores authentic-v1-f-win
    uv run python -m authentic.eval.test_bands --calibration runs/models/v1-j/calibration-browser.json \
        --browser runs/check-v1j/test-browser

Scores come from runs/scores/<testset>/<scores>.parquet (`authentic.eval.run`), or with --browser from the
in-browser engine's raw outputs, <dir>/<testset>.jsonl (`e2e/check-engine.mjs raw`, P(AI) = max over windows).
A row's bucket is chosen by its word count as the server does (`authentic.server.calibration`); rows under the
smallest bucket get no verdict and are left out, as are cookie and consent banners (`boilerplate`), which the
extension never reads. Percentages are of each set's labelled rows that get one.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from authentic.eval import testsets
from authentic.eval.run import load_scores
from authentic.server import calibration as C

SETS = [
    "work_docs",
    "linkedin",
    "raid",
    "social_mirrors",
    "wild_pre2023",
    "wild_2026",
    "aitdna",
    "multisocial_en",
]
LENGTHS = ["100", "full"]


def clopper_pearson(k: int, n: int, a: float = 0.05) -> tuple[float, float]:
    lo = beta.ppf(a / 2, k, n - k + 1) if k else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def browser_scores(path: Path) -> pd.Series:
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    return pd.Series({r["id"]: max(w["p"] for w in r["windows"]) for r in rows})


def bands(cal: C.Calibration, p: np.ndarray, n_words: np.ndarray) -> np.ndarray:
    out = []
    for pi, n in zip(p, n_words, strict=True):
        k = cal.bucket(int(n))
        out.append(None if k is None else k.band(k.scale(float(pi))))
    return np.array(out, dtype=object)


def table(cal: C.Calibration, scores_for, sets: list[str]) -> pd.DataFrame:
    rows = []
    for ts in sets:
        p = scores_for(ts)
        if p is None:
            continue
        df = testsets.load(ts)
        df = df[
            df.length_bucket.isin(LENGTHS) & ~df.boilerplate & df.id.isin(p.index)
        ].copy()
        df["n"] = df.text.map(testsets.n_words)
        df["band"] = bands(cal, p.loc[df.id].to_numpy(), df.n.to_numpy())
        df = df[df.band.notna()]
        for length in LENGTHS:
            d = df[df.length_bucket == length]
            h, a = d[d.label == 0].band, d[d.label == 1].band
            k = int((h == "ai").sum())
            lo, hi = clopper_pearson(k, len(h)) if len(h) else (np.nan, np.nan)
            rows.append(
                {
                    "set": ts,
                    "length": length,
                    "humans": len(h),
                    "human_in_AI": f"{100 * k / len(h):.1f} ({k}/{len(h)}; {100 * lo:.1f}-{100 * hi:.1f})"
                    if len(h)
                    else "",
                    "human_unsure": f"{100 * (h == 'unsure').mean():.1f}"
                    if len(h)
                    else "",
                    "ai": len(a),
                    "ai_in_human": f"{100 * (a == 'human').mean():.1f}"
                    if len(a)
                    else "",
                    "ai_unsure": f"{100 * (a == 'unsure').mean():.1f}"
                    if len(a)
                    else "",
                    "ai_in_AI": f"{100 * (a == 'ai').mean():.1f}" if len(a) else "",
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--calibration", type=Path, required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--scores", help="a detector name under runs/scores/<testset>/")
    src.add_argument(
        "--browser", type=Path, help="a folder of <testset>.jsonl raw engine outputs"
    )
    p.add_argument("--sets", nargs="+", default=SETS)
    args = p.parse_args()
    cal = C.load(args.calibration, 512, 384)

    def scores_for(ts: str) -> pd.Series | None:
        if args.browser:
            f = args.browser / f"{ts}.jsonl"
            return browser_scores(f) if f.exists() else None
        s = load_scores(ts, args.scores)
        return None if s is None else s.set_index("id").p_ai

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table(cal, scores_for, args.sets).to_string(index=False))


if __name__ == "__main__":
    main()
