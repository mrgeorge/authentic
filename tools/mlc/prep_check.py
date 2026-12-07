"""Inputs for check_v1j.sh, from the local data (they stay in the check's folder, outside the repo):

- val.json: every validation row as {id, text};
- splices.json: the validation splices and their human sources (spans.load_splice_docs), as {id, text};
- bench.json: {feed: 60 texts, single: 10 texts}, validation texts of 75-300 words, a fixed sample.

  python prep_check.py <check dir>     (repo env; CPU only)
"""

import json
import sys
from pathlib import Path

import pandas as pd

from authentic import DATA_DIR
from authentic.eval import spans

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
val = pd.read_parquet(DATA_DIR / "train" / "val.parquet")
(out / "val.json").write_text(
    json.dumps([{"id": i, "text": t} for i, t in zip(val.id, val.text)])
)
docs = spans.load_splice_docs(val)
(out / "splices.json").write_text(
    json.dumps([{"id": d, "text": t} for d, t in zip(docs.doc_id, docs.text)])
)
words = val.text.str.split().str.len()
pool = val[(words >= 75) & (words <= 300)].sample(70, random_state=20261128)
(out / "bench.json").write_text(
    json.dumps({"feed": list(pool.text[:60]), "single": list(pool.text[60:])})
)
print(
    f"{out}: {len(val)} validation rows, {len(docs)} splice docs, bench of {len(pool)} texts"
)
