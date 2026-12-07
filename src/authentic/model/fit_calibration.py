"""Fit and check a run's calibration: fit on one half of validation by group,
check on the other, refit on all.

    uv run python -m authentic.model.fit_calibration [--run v1-f] [--source mlx|browser] [--write]

- `--source mlx` (the server): `authentic-<run>-win` trainset scores and val{75,100,150}-<run> views. Without a
  `-win` file, the first-512 scores are used with the multi-window rows replaced by `--win-override`'s.
- `--source browser` (the extension): the browser build's own scores from `e2e/check-engine.mjs raw`,
  `<browser-dir>/val.jsonl` (max over windows) and val{75,100,150}.jsonl. Writes calibration-browser.json.
"""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import beta

from authentic import RUNS_DIR
from authentic.model import calibration as C

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="v1-f")
ap.add_argument("--source", choices=["mlx", "browser"], default="mlx")
ap.add_argument(
    "--browser-dir", help="check-engine.mjs outputs (default runs/check-<run>/<run>)"
)
ap.add_argument(
    "--win-override", help="MLX window scores for the multi-window rows (id, p_ai)"
)
ap.add_argument("--write", action="store_true")
args = ap.parse_args()
RUN, SOURCE = args.run, args.source
PROCEDURE = f"authentic.model.fit_calibration --run {RUN} --source {SOURCE}"
EDGES = (75, 100, 150, 250)
v = pd.read_parquet(
    "data/train/val.parquet",
    columns=["id", "label", "group", "kind", "workflow", "n_words"],
)


def browser_scores(path):
    """P(AI) per id from a check-engine.mjs jsonl: the max over its windows."""
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    return pd.Series({r["id"]: max(w["p"] for w in r["windows"]) for r in rows})


if SOURCE == "mlx":
    P = RUNS_DIR / "reports" / "post"
    score = {
        n: pd.read_parquet(P / f"val{n}-{RUN}.parquet").set_index("id").p_ai
        for n in (75, 100, 150)
    }
    win = RUNS_DIR / "scores" / "trainset" / f"authentic-{RUN}-win.parquet"
    if win.exists():
        score[250] = pd.read_parquet(win).set_index("id").p_ai
    else:
        first = pd.read_parquet(
            RUNS_DIR / "scores" / "trainset" / f"authentic-{RUN}.parquet"
        )
        over = pd.read_parquet(args.win_override).set_index("id").p_ai
        s = first.set_index("id").p_ai.copy()
        assert over.index.isin(s.index).all()
        s.loc[over.index] = over
        score[250] = s
        print(
            f"250+: first-512 scores, {len(over)} multi-window rows from {args.win_override}"
        )
else:
    D = args.browser_dir or str(RUNS_DIR / f"check-{RUN.replace('-', '')}" / RUN)
    score = {n: browser_scores(f"{D}/val{n}.jsonl") for n in (75, 100, 150)}
    score[250] = browser_scores(f"{D}/val.jsonl")


def bucket(n):  # rows of each bucket's calibration view
    d = v[v.n_words >= n].copy()
    d["p"] = d.id.map(score[n]).to_numpy()
    assert d.p.notna().all(), n
    return d


B = {n: bucket(n) for n in EDGES}


def cp(k, n):
    return (
        beta.ppf(0.025, k, n - k + 1) if k else 0.0,
        beta.ppf(0.975, k + 1, n - k) if k < n else 1.0,
    )


def ece(y, p, bins=15):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e


cal = lambda d: d[
    (d.label == 0) | d.workflow.isin(["brief", "notes", "short", "polish"])
]


def fit(d):
    c = cal(d)
    t = C.fit_temperature(c.label, c.p)
    return C.Bands.fit(c.label.to_numpy(), C.apply_temperature(c.p.to_numpy(), t)), t


def shares(d, bands, t):
    dec = np.array([bands.decide(s) for s in C.apply_temperature(d.p.to_numpy(), t)])
    return dec


# held-out halves by group
groups = v.group.unique()
rng = np.random.default_rng(0)
A = set(rng.choice(groups, len(groups) // 2, replace=False))
rows = []
ok_all = True
for n in EDGES:
    d = B[n]
    a, b = d[d.group.isin(A)], d[~d.group.isin(A)]
    bands, t = fit(a)
    cb = cal(b)
    dec = shares(cb, bands, t)
    h, ai = cb.label.to_numpy() == 0, cb.label.to_numpy() == 1
    kh, nh = int((dec[h] == C.AI).sum()), int(h.sum())
    ka, na = int((dec[ai] == C.HUMAN).sum()), int(ai.sum())
    lo_h, hi_h = cp(kh, nh)
    lo_a, hi_a = cp(ka, na)
    y, p = cb.label.to_numpy().astype(float), cb.p.to_numpy()
    e0, e1 = ece(y, p), ece(y, C.apply_temperature(p, t))
    ok = lo_h <= 0.01 and lo_a <= 0.05 and e1 < e0
    ok_all &= ok
    rows.append(
        {
            "bucket": f"{n}+",
            "T": round(t, 3),
            "ai_above": bands.ai_above,
            "human_below": bands.human_below,
            "human_in_AI": f"{100 * kh / nh:.2f}% [{100 * lo_h:.2f}, {100 * hi_h:.2f}] n={nh}",
            "ai_in_human": f"{100 * ka / na:.2f}% [{100 * lo_a:.2f}, {100 * hi_a:.2f}] n={na}",
            "ai_unsure": f"{100 * (dec[ai] == C.UNSURE).mean():.1f}%",
            "human_unsure": f"{100 * (dec[h] == C.UNSURE).mean():.1f}%",
            "ECE": f"{e0:.4f} -> {e1:.4f}",
            "holds": ok,
        }
    )
print("HELD-OUT HALF (fit on half A, measured on half B)")
print(pd.DataFrame(rows).to_string(index=False))
print("all buckets hold:", ok_all)
# refit on all validation and report
out = {
    "run": RUN,
    "scores": SOURCE,
    "procedure": PROCEDURE,
    "alpha_human": 0.01,
    "alpha_ai": 0.05,
    "aggregation": {
        "250": "max over 512-token windows, stride 384",
        "else": "first N words, one window",
    },
    "buckets": [],
    "note": "ai_above and human_below are on temperature-scaled P(AI): sigmoid(logit(p) / temperature). Under 75 words: no verdict.",
}
rep = []
for n in EDGES:
    d = B[n]
    bands, t = fit(d)
    out["buckets"].append(
        {
            "min_words": n,
            "temperature": t,
            "ai_above": bands.ai_above,
            "human_below": bands.human_below,
            "n_human": int((cal(d).label == 0).sum()),
            "n_ai": int((cal(d).label == 1).sum()),
        }
    )
    dec = shares(d, bands, t)
    for name, m in (
        ("human", d.label == 0),
        ("AI (calibrated)", d.workflow.isin(["brief", "notes", "short", "polish"])),
        ("polish", d.workflow == "polish"),
        ("splice", d.workflow == "splice"),
        ("LinkedIn humans", (d.label == 0) & (d.kind == "LinkedIn post")),
    ):
        x = dec[m.to_numpy()]
        rep.append(
            {
                "bucket": f"{n}+",
                "texts": name,
                "n": len(x),
                "likely_AI": f"{100 * (x == C.AI).mean():.1f}",
                "unsure": f"{100 * (x == C.UNSURE).mean():.1f}",
                "likely_human": f"{100 * (x == C.HUMAN).mean():.1f}",
            }
        )
print("\nREFIT ON ALL VALIDATION: band shares (%)")
print(pd.DataFrame(rep).to_string(index=False))
# human likely-AI rate by kind at 100+ and 250+
for n in (100, 250):
    d = B[n]
    bands, t = fit(d)
    h = d[d.label == 0]
    dec = shares(h, bands, t)
    print(
        f"\nhumans in 'likely AI' by kind, {n}+ bucket:",
        (
            pd.Series(dec == C.AI, index=h.kind)
            .groupby(level=0)
            .agg(["mean", "size"])
            .assign(mean=lambda x: (100 * x["mean"]).round(1))
        ).to_string(),
    )
# external validation (first 512 tokens and first 100 words, from training-time MLX preds; reported only)
ev = (
    None
    if SOURCE == "browser"
    else pd.read_parquet(
        "data/external/val.parquet", columns=["id", "label", "workflow"]
    )
)
step = json.loads((RUNS_DIR / "models" / RUN / "best.json").read_text())["step"]
x = (
    None
    if ev is None
    else ev.merge(
        pd.read_parquet(f"runs/models/{RUN}/preds/ext-step{step:05d}.parquet"), on="id"
    )
)
for col, n in () if x is None else (("p_100", 100), ("p_full", 250)):
    b = out["buckets"][EDGES.index(n)]
    bands = C.Bands(b["ai_above"], b["human_below"])
    dec = np.array(
        [
            bands.decide(s)
            for s in C.apply_temperature(x[col].to_numpy(), b["temperature"])
        ]
    )
    for lab in (0, 1):
        m = (x.label == lab).to_numpy()
        print(
            f"external {col} with the {n}+ bands, label {lab}: likely AI {100 * (dec[m] == C.AI).mean():.1f}%, unsure {100 * (dec[m] == C.UNSURE).mean():.1f}%, likely human {100 * (dec[m] == C.HUMAN).mean():.1f}%"
        )
if args.write:
    name = "calibration.json" if SOURCE == "mlx" else "calibration-browser.json"
    (RUNS_DIR / "models" / RUN / name).write_text(json.dumps(out, indent=1))
    print("wrote", name)
