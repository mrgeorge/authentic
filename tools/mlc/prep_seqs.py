# ruff: noqa: SIM115  (one-shot script: files are read or written once)
"""Token sequences for the same validation rows engine_score.py used (sample(limit, random_state=0)).

  python prep_seqs.py <val.parquet> <tokenizer dir> <out.pkl> [limit]
Writes ids, labels, jobs (row, kind, window) and seqs, mirroring MLX scoring: canon-2, 512/384 windows, first 100 words."""

import pickle
import sys

import pandas as pd
from transformers import AutoTokenizer

from authentic.data.canonical import NORMALIZERS
from authentic.model.train import first_words, windows

val_path, tok_dir, out = sys.argv[1:4]
limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
val = pd.read_parquet(val_path, columns=["id", "text", "label"])
if limit:
    val = val.sample(limit, random_state=0)
norm, tok = NORMALIZERS["canon-2"], AutoTokenizer.from_pretrained(tok_dir)
jobs, seqs = [], []
for i, text in enumerate(val.text):
    nt = norm(text)
    ids = tok.encode(nt)
    for wi, (s, e) in enumerate(windows(len(ids))):
        jobs.append((i, "win", wi))
        seqs.append(ids[s:e])
    jobs.append((i, "100", 0))
    seqs.append(tok.encode(first_words(nt, 100))[:512])
pickle.dump(
    {"id": val.id.tolist(), "label": val.label.tolist(), "jobs": jobs, "seqs": seqs},
    open(out, "wb"),
)
print(f"{len(val)} rows, {len(seqs)} sequences, {sum(map(len, seqs))} tokens")
