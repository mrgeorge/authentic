# ruff: noqa: SIM115  (one-shot script: files are read or written once)
"""Token-head spans: MLC q4f16_1 vs MLX v1-f on the validation splices, with spans.py's own metrics (read-only use)."""

import pickle
import sys

import numpy as np

from authentic import RUNS_DIR
from authentic.data.canonical import NORMALIZERS
from authentic.eval import spans

S = sys.argv[
    1
]  # the folder with spans-val.pkl (prep_spans.py) and spans-val-probs.pkl (score_mlc.py --tokens)
ref = pickle.load(
    open(RUNS_DIR / "spans" / "authentic-v1-f.val-splice.tokens.pkl", "rb")
)
prep = pickle.load(open(f"{S}/spans-val.pkl", "rb"))
probs = pickle.load(open(f"{S}/spans-val-probs.pkl", "rb"))
acc = {k: np.zeros((v["n"], 3)) for k, v in prep["docs"].items()}
cnt = {k: np.zeros(v["n"]) for k, v in prep["docs"].items()}
for (doc, a, b), p in zip(prep["jobs"], probs):
    acc[doc][a:b] += p
    cnt[doc][a:b] += 1
mlc = {
    k: {
        "text": v["text"],
        "probs": (acc[k] / cnt[k][:, None]).astype(np.float32),
        "start": v["start"],
        "end": v["end"],
    }
    for k, v in prep["docs"].items()
}
a = np.concatenate([1 - ref[k]["probs"][:, 0] for k in ref])
b = np.concatenate([1 - mlc[k]["probs"][:, 0] for k in ref])
am = np.concatenate([ref[k]["probs"].argmax(1) for k in ref])
bm = np.concatenate([mlc[k]["probs"].argmax(1) for k in ref])
print(
    f"tokens: {len(a)}; P(not human) Pearson {np.corrcoef(a, b)[0, 1]:.4f}, mean MLC - MLX {np.mean(b - a):+.4f}; argmax agreement {np.mean(am == bm):.4f}"
)
docs = spans.load_splice_docs()
norm = NORMALIZERS["canon-2"]
res = {}
for name, st in [("MLX", ref), ("MLC", mlc)]:
    sc = spans.v1_word_scores(docs, st, norm)
    res[name] = spans.within_doc(docs, sc)
    ev = spans.evaluate(docs, sc)
    print(
        name,
        f"within-doc AUROC {res[name].mean():.4f}",
        {k: round(v, 4) for k, v in ev.items()},
    )
d, lo, hi = spans._paired(res["MLX"], res["MLC"])
print(
    f"MLC - MLX within-doc AUROC: {d:+.4f} (95% CI {lo:+.4f} to {hi:+.4f}), n={len(res['MLC'])} mixed docs"
)
