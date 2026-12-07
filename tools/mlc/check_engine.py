# ruff: noqa: SIM115  (one-shot script: files are read or written once)
"""A browser-engine build (MLC q4f16_1 on WebGPU, through the extension) against the same run in MLX, on the full
validation set and its splices. check_v1j.sh makes the inputs; this prints the comparison as markdown.

- **Detection:** AUROC and TPR at 1% FPR, each engine at its own threshold, for three aggregations: max over
  windows (what the extension uses), the first 512 tokens, and the first 100 words. Each comes with a paired
  bootstrap interval on the TPR difference.
- **Mostly-AI texts:** TPR at those thresholds on AI rows whose AI share is at least 0.5 (train.ai_share), with
  splices left out.
- **Spans:** within-document AUROC of the token head on the validation splices (spans.py's own metrics), paired
  by document.
- **Threshold:** the engine's refit windows threshold. With --write-threshold it goes into the build's
  authentic-model.json, which is where the extension reads it.
- **Speed:** from the bench files, if present.

  python check_engine.py <check dir> <run> [--write-threshold <weights dir>/authentic-model.json]   (repo env, CPU)
"""

import hashlib
import json
import pickle
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from authentic import DATA_DIR, RUNS_DIR
from authentic.data.canonical import INFERENCE, NORMALIZERS
from authentic.eval import spans
from authentic.eval.metrics import auroc, rate_above, threshold_at_fpr
from authentic.model import train

C, RUN = Path(sys.argv[1]), sys.argv[2]
WRITE = (
    Path(sys.argv[sys.argv.index("--write-threshold") + 1])
    if "--write-threshold" in sys.argv
    else None
)
B = C / RUN  # the browser engine's outputs
cfg = json.loads((RUNS_DIR / "models" / RUN / "config.json").read_text())
version = cfg.get("normalize", "none")
norm = INFERENCE.get(version, NORMALIZERS[version])


def jsonl(p: Path) -> dict:
    return {r["id"]: r for r in map(json.loads, open(p))}


def sha(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


val = pd.read_parquet(DATA_DIR / "train" / "val.parquet")
full, first100 = jsonl(B / "val.jsonl"), jsonl(B / "val100.jsonl")
missing = [i for i in val.id if i not in full or i not in first100]
assert not missing, f"{len(missing)} validation rows not scored by the browser engine"
engine = next(iter(full.values()))
print(f"## {engine['model']} ({engine['version']}) against MLX {RUN}\n")

# the same text on both sides: canon-3 in TS and in Python, and the 100-word cut
canon = [norm(t) for t in val.text]
bad = sum(full[i]["sha256"] != sha(t) for i, t in zip(val.id, canon))
bad100 = sum(
    first100[i]["sha256"] != sha(train.first_words(t, 100))
    for i, t in zip(val.id, canon)
)
print(
    f"canonical text: {len(val) - bad}/{len(val)} rows identical in TS and Python ({len(val) - bad100} for the 100-word cut)"
)

df = val[["id", "label", "workflow"]].copy()
df["bwin"] = [
    max(w["p"] for w in full[i]["windows"]) if full[i]["windows"] else 0.0
    for i in df.id
]
df["b512"] = [full[i]["windows"][0]["p"] if full[i]["windows"] else 0.0 for i in df.id]
df["b100"] = [
    first100[i]["windows"][0]["p"] if first100[i]["windows"] else 0.0 for i in df.id
]
nwin = np.array([len(full[i]["windows"]) for i in df.id])
m512 = pd.read_parquet(RUNS_DIR / "scores" / "trainset" / f"authentic-{RUN}.parquet")[
    ["id", "p_ai"]
]
m100 = pd.read_parquet(RUNS_DIR / "reports" / "post" / f"val100-{RUN}.parquet")[
    ["id", "p_ai"]
]
mwin_multi = pd.read_parquet(C / "mlx-win.parquet")
df = df.merge(m512.rename(columns={"p_ai": "m512"}), on="id", how="left")
df = df.merge(m100.rename(columns={"p_ai": "m100"}), on="id", how="left")
df = df.merge(mwin_multi.rename(columns={"p_ai": "mwin_multi"}), on="id", how="left")
assert set(mwin_multi.id) == set(df.id[nwin > 1]), (
    "mlx-win.parquet is not the multi-window rows"
)
df["mwin"] = np.where(nwin > 1, df.mwin_multi, df.m512)
assert df[["m512", "m100", "mwin"]].notna().all().all(), (
    df[["m512", "m100", "mwin"]].isna().sum()
)
y = df.label.to_numpy()
print(
    f"validation: {len(df)} rows ({(y == 0).sum()} human, {(y == 1).sum()} AI), {(nwin > 1).sum()} longer than one window\n"
)

share = train.ai_share(
    val.label.to_numpy(np.float32), train.doc_targets(val)[1], val.workflow.to_numpy()
)
mostly = (y == 1) & (share >= 0.5) & (df.workflow.to_numpy() != "splice")


def fit(s: np.ndarray, idx: np.ndarray) -> tuple[float, float]:
    t = threshold_at_fpr(s[idx][y[idx] == 0], 0.01)
    return t, rate_above(s[idx][y[idx] == 1], t)


rng = np.random.default_rng(0)
boots = [rng.integers(0, len(df), len(df)) for _ in range(1000)]
every = np.arange(len(df))
print(
    "| aggregation | MLX AUROC | engine AUROC | MLX threshold | engine threshold | MLX TPR@1% | engine TPR@1% | engine - MLX (95% CI) | mostly-AI TPR, MLX | mostly-AI TPR, engine | Pearson r |"
)
print("|---|---|---|---|---|---|---|---|---|---|---|")
thresholds = {}
for name, m, b in [
    ("windows (max)", "mwin", "bwin"),
    ("first 512 tokens", "m512", "b512"),
    ("first 100 words", "m100", "b100"),
]:
    sm, sb = df[m].to_numpy(), df[b].to_numpy()
    tm, rm = fit(sm, every)
    tb, rb = fit(sb, every)
    thresholds[b] = tb
    d = [fit(sb, i)[1] - fit(sm, i)[1] for i in boots]
    lo, hi = np.quantile(d, [0.025, 0.975])
    print(
        f"| {name} | {auroc(y, sm):.4f} | {auroc(y, sb):.4f} | {tm:.5f} | {tb:.5f} | {100 * rm:.2f} | {100 * rb:.2f} | "
        f"{100 * (rb - rm):+.2f} ({100 * lo:+.2f} to {100 * hi:+.2f}) | {100 * rate_above(sm[mostly], tm):.2f} | "
        f"{100 * rate_above(sb[mostly], tb):.2f} | {np.corrcoef(sm, sb)[0, 1]:.4f} |"
    )
print(f"\nmostly-AI rows (AI share >= 0.5, no splices): {mostly.sum()}")

print("\nTPR by workflow, windows, each at its own threshold:")
tm = fit(df.mwin.to_numpy(), every)[0]
for wf, g in df[df.label == 1].groupby("workflow"):
    print(
        f"  {wf:>8s} (n={len(g)}): MLX {100 * rate_above(g.mwin.to_numpy(), tm):.2f}  engine {100 * rate_above(g.bwin.to_numpy(), thresholds['bwin']):.2f}"
    )

# spans: the token head on the validation splices
docs = spans.load_splice_docs(val)
sp = jsonl(B / "splices.jsonl")
ref = pickle.load(
    open(RUNS_DIR / "spans" / f"authentic-{RUN}.val-splice.tokens.pkl", "rb")
)
mine, mismatch = {}, 0
for d in docs.itertuples():
    r = sp[d.doc_id]
    text = norm(d.text)
    mismatch += r["sha256"] != sha(text)
    mine[d.doc_id] = {
        "text": text,
        "probs": np.array(r["probs"], np.float32).reshape(-1, 3),
        "start": np.array(r["start"]),
        "end": np.array(r["end"]),
    }
assert not mismatch, f"{mismatch} splice docs normalize differently in TS and Python"
a = np.concatenate([1 - ref[k]["probs"][:, 0] for k in ref])
b = np.concatenate([1 - mine[k]["probs"][:, 0] for k in ref])
print(
    f"\nspans: {len(docs)} docs, {len(a)} tokens; P(not human) Pearson {np.corrcoef(a, b)[0, 1]:.4f}, mean engine - MLX {np.mean(b - a):+.4f}"
)
res = {}
for name, st in [("MLX", ref), ("engine", mine)]:
    sc = spans.v1_word_scores(docs, st, norm)
    res[name] = spans.within_doc(docs, sc)
    ev = spans.evaluate(docs, sc)
    print(
        f"  {name}: within-doc AUROC {res[name].mean():.4f}; {', '.join(f'{k} {v:.4f}' for k, v in ev.items())}"
    )
dd, lo, hi = spans._paired(res["MLX"], res["engine"])
print(
    f"  engine - MLX within-doc AUROC: {dd:+.4f} (95% CI {lo:+.4f} to {hi:+.4f}), {len(res['engine'])} mixed docs"
)

t = thresholds["bwin"]
print(f"\nengine threshold (1% FPR, max over windows, full validation): {t:.5f}")
if WRITE:
    m = json.loads(WRITE.read_text())
    m.update(
        threshold=round(float(t), 5),
        fpr=0.01,
        threshold_fit=f"tools/mlc/check_engine.py: 1% FPR on {(y == 0).sum()} validation humans, max over windows, {datetime.now(UTC):%Y-%m-%d}",
    )
    WRITE.write_text(json.dumps(m, indent=1) + "\n")
    print(f"written to {WRITE}")

rows = []
for p in sorted(C.glob("bench-*.json")):
    r = json.loads(p.read_text())
    rows.append(
        f"| {r['model']} | {r['load_s']:.1f} s | {r['single_median_ms']:.0f} ms | {r['size']['feed']['texts']} posts, "
        f"{r['size']['feed']['tokens']} tokens | {min(r['feed_runs_s']):.2f} s | {r['feed_posts_per_s']:.2f} | {r['feed_tokens_per_s']:.0f} |"
    )
if rows:
    print(f"\n## Speed ({r['adapter']}; same texts for each build)\n")
    print(
        "| build | load | one post (median) | feed | feed time (best of 3) | posts/s | tokens/s |"
    )
    print("|---|---|---|---|---|---|---|")
    print("\n".join(rows))
