# ruff: noqa: SIM115  (one-shot script: files are read or written once)
import json
import pickle
import sys

import numpy as np
import pandas as pd

r = json.load(open(sys.argv[1]))
d = pickle.load(open(sys.argv[2], "rb"))
n = len(d["id"])
sig = lambda x: 1 / (1 + np.exp(-x))
res = {
    "p512": np.full(n, np.nan),
    "inv512": np.full(n, np.nan),
    "pwin": np.full(n, -1.0),
    "p100": np.full(n, np.nan),
}
for (i, kind, wi), doc in zip(r["jobs"], r["docs"]):
    p, inv = float(sig(doc[0])), float(sig(doc[1]))
    if kind == "win":
        res["pwin"][i] = max(res["pwin"][i], p)
        if wi == 0:
            res["p512"][i], res["inv512"][i] = p, inv
    else:
        res["p100"][i] = p
pd.DataFrame({"id": d["id"], "label": d["label"], **res}).to_parquet(
    sys.argv[3], index=False
)
