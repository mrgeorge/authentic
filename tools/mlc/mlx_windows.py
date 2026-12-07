# ruff: noqa: SIM115  (one-shot script: files are read or written once)
"""MLX window scores (max over 512-token windows every 384) for the validation rows longer than one window.

Rows of one window score the same as their first 512 tokens (runs/scores/trainset/authentic-<run>.parquet), so
only the longer ones run. Which rows those are comes from the browser engine's own window counts (the tokenizers
agree: test/engine.test.ts).

  python mlx_windows.py <run> <browser val.jsonl> <out.parquet>     (repo env; uses the GPU)
"""

import json
import sys
import time

import pandas as pd

from authentic import DATA_DIR
from authentic.detectors.authentic_mlx import AuthenticMLX

run, browser, out = sys.argv[1:4]
rows = [json.loads(line) for line in open(browser)]
ids = [r["id"] for r in rows if len(r["windows"]) > 1]
val = (
    pd.read_parquet(DATA_DIR / "train" / "val.parquet", columns=["id", "text"])
    .set_index("id")
    .loc[ids]
)
det = AuthenticMLX(run, f"authentic-{run}-win", windows=True)
t0 = time.time()
res = det.score(list(val.text))
pd.DataFrame({"id": ids, "p_ai": res["p_ai"]}).to_parquet(out, index=False)
print(f"{len(ids)} multi-window rows in {time.time() - t0:.0f}s")
