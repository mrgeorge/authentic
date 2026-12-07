"""MLC q4f16_1 (native Metal = Chrome WebGPU) vs MLX v1-f on the full validation set: AUROC, the 1%-FPR threshold refit,
TPR at that threshold (with a paired bootstrap on the difference), and TPR by workflow for windows."""

import sys

import numpy as np
import pandas as pd

from authentic import DATA_DIR, RUNS_DIR
from authentic.eval.metrics import auroc, rate_above, threshold_at_fpr

S, R = (
    sys.argv[1],
    RUNS_DIR,
)  # S: the folder with mlc-val.parquet and mlx-win-ai.parquet
val = pd.read_parquet(
    DATA_DIR / "train" / "val.parquet", columns=["id", "label", "workflow"]
)
mlc = pd.read_parquet(f"{S}/mlc-val.parquet")
f512 = pd.read_parquet(f"{R}/scores/trainset/authentic-v1-f.parquet")[["id", "p_ai"]]
f100 = pd.read_parquet(f"{R}/reports/post/val100-v1-f.parquet")[["id", "p_ai"]]
win_h = pd.read_parquet(f"{R}/scores/trainset/authentic-v1-f-win.parquet")[
    ["id", "p_ai"]
]
win_ai_multi = pd.read_parquet(f"{S}/mlx-win-ai.parquet")
# MLX windows: humans stored; AI rows with one window = their first-512 score; longer AI rows scored by mlx_win_ai.py
ai_single = f512[f512.id.isin(val.id[val.label == 1]) & ~f512.id.isin(win_ai_multi.id)]
fwin = pd.concat([win_h, ai_single, win_ai_multi])
df = val.merge(mlc, on=["id", "label"])
for name, ref in [("m512", f512), ("m100", f100), ("mwin", fwin)]:
    df = df.merge(ref.rename(columns={"p_ai": name}), on="id", how="left")
assert df[["m512", "m100", "mwin"]].notna().all().all() and len(df) == len(val), (
    df.isna().sum()
)
y = df.label.values


def tpr_fit(s, idx):
    t = threshold_at_fpr(s[idx][y[idx] == 0], 0.01)
    return t, rate_above(s[idx][y[idx] == 1], t)


rng = np.random.default_rng(0)
boots = [rng.integers(0, len(df), len(df)) for _ in range(1000)]
allidx = np.arange(len(df))
print(f"validation: {len(df)} rows ({(y == 0).sum()} human, {(y == 1).sum()} AI)\n")
print(
    "| aggregation | MLX AUROC | MLC AUROC | MLX threshold | MLC threshold | MLX TPR | MLC TPR | MLC - MLX (95% CI) |"
)
print("|---|---|---|---|---|---|---|---|")
for agg, m, c in [
    ("first 512 tokens", "m512", "p512"),
    ("first 100 words", "m100", "p100"),
    ("windows (max)", "mwin", "pwin"),
]:
    sm, sc = df[m].values, df[c].values
    tm, rm = tpr_fit(sm, allidx)
    tc, rc = tpr_fit(sc, allidx)
    diffs = [tpr_fit(sc, b)[1] - tpr_fit(sm, b)[1] for b in boots]
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    print(
        f"| {agg} | {auroc(y, sm):.4f} | {auroc(y, sc):.4f} | {tm:.5f} | {tc:.5f} | {100 * rm:.2f} | {100 * rc:.2f} | "
        f"{100 * (rc - rm):+.2f} ({100 * lo:+.2f} to {100 * hi:+.2f}) |"
    )
    if agg.startswith("windows"):
        stored = 0.9688930511474609
        print(
            f"\nMLC windows at MLX's stored threshold {stored:.5f}: FPR {100 * rate_above(sc[y == 0], stored):.2f}%, "
            f"TPR {100 * rate_above(sc[y == 1], stored):.2f}%"
        )
        print("\nTPR by workflow, windows, each at its own refit threshold:")
        for wf, g in df[df.label == 1].groupby("workflow"):
            print(
                f"  {wf:>10s} (n={len(g)}): MLX {100 * rate_above(g[m].values, tm):.2f}  MLC {100 * rate_above(g[c].values, tc):.2f}"
            )
