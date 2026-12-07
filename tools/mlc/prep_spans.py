# ruff: noqa: SIM115  (one-shot script: files are read or written once)
"""Token windows for the docs in MLX's span cache, exactly as predict_tokens reads them (offsets, 512/384 windows).

python prep_spans.py <tokens.pkl> <tokenizer dir> <out.pkl>"""

import pickle
import sys

import numpy as np
from transformers import AutoTokenizer

from authentic.model.train import windows

ref = pickle.load(open(sys.argv[1], "rb"))
tok = AutoTokenizer.from_pretrained(sys.argv[2])
docs, jobs, seqs = {}, [], []
for doc_id, s in ref.items():
    enc = tok(s["text"], add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    off = np.array(enc["offset_mapping"], dtype=np.int64).reshape(-1, 2)
    assert len(ids) == len(s["probs"]) and (off[:, 0] == s["start"]).all(), doc_id
    docs[doc_id] = {
        "text": s["text"],
        "start": off[:, 0],
        "end": off[:, 1],
        "n": len(ids),
    }
    for a, b in windows(len(ids)):
        jobs.append((doc_id, a, b))
        seqs.append(ids[a:b])
pickle.dump({"docs": docs, "jobs": jobs, "seqs": seqs}, open(sys.argv[3], "wb"))
print(f"{len(docs)} docs, {len(seqs)} windows, {sum(map(len, seqs))} tokens")
