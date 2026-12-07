# ruff: noqa: SIM115  (one-shot script: files are read or written once)
"""MLX v1-f window scores (max over 512/384 windows) for the validation AI rows that span more than one window.

python mlx_win_ai.py <seqs-val.pkl> <out.parquet>"""

import pickle
import sys
import time

import pandas as pd

from authentic import DATA_DIR
from authentic.detectors.authentic_mlx import AuthenticMLX

d = pickle.load(open(sys.argv[1], "rb"))
nwin = [0] * len(d["id"])
for i, kind, _ in d["jobs"]:
    nwin[i] += kind == "win"
ids = [x for x, n, l in zip(d["id"], nwin, d["label"]) if n > 1 and l == 1]
val = (
    pd.read_parquet(DATA_DIR / "train" / "val.parquet", columns=["id", "text"])
    .set_index("id")
    .loc[ids]
)
det = AuthenticMLX("v1-f", "authentic-v1-f-win", windows=True)
t0 = time.time()
out = det.score(list(val.text))
pd.DataFrame({"id": ids, "p_ai": out["p_ai"]}).to_parquet(sys.argv[2], index=False)
print(f"{len(ids)} rows in {time.time() - t0:.0f}s")
