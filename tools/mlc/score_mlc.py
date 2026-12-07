# ruff: noqa: SIM115  (one-shot script: files are read or written once)
"""Score prep_seqs.py sequences with the MLC-compiled v1-f (heads inside the `score` function).

python score_mlc.py <lib> <weights dir> <seqs.pkl> <out.parquet> [device]
python score_mlc.py <lib> <weights dir> <spans.pkl> <probs.pkl> metal --tokens   # token-head softmax per window
"""

import json
import pickle
import sys
import time

import numpy as np
import pandas as pd
import tvm
from tvm import relax
from tvm.contrib import tvmjs
from tvm_ffi import Shape as ShapeTuple

lib, wdir, seqs_path, out_path = sys.argv[1:5]
dev = tvm.device(sys.argv[5] if len(sys.argv) > 5 else "metal")
ex = tvm.runtime.load_module(lib)
md = json.loads(relax.VirtualMachine(ex, tvm.cpu())["_metadata"]())
vm = relax.VirtualMachine(ex, dev).module
params, meta = tvmjs.load_tensor_cache(wdir, dev)
params = [params[p["name"]] for p in md["params"]]
g = tvm.get_global_func
add, begin, end, remove = (
    g(f"vm.builtin.kv_state_{n}")
    for n in ("add_sequence", "begin_forward", "end_forward", "remove_sequence")
)
reshape = g("vm.builtin.reshape")
S = lambda *v: ShapeTuple(list(v))
kv = vm["create_tir_paged_kv_cache"](S(1), S(4096), S(512), S(16), S(0))
rnn = vm["create_rnn_state"](S(1), S(1))
embed, score = vm["embed"], vm["score"]
sig = lambda x: 1 / (1 + np.exp(-x))


def run(ids):
    n = len(ids)
    e = embed(tvm.runtime.tensor(np.array(ids, "int32"), dev), params)
    e = reshape(e, S(1, n, e.shape[-1]))
    for st in (kv, rnn):
        add(st, 0)
        begin(st, S(0), S(n))
    out = score(e, kv, rnn, params)
    for st in (kv, rnn):
        end(st)
        remove(st, 0)
    return out[0].numpy()[0], out[1].numpy()[0]


if (
    len(sys.argv) > 6 and sys.argv[6] == "--tokens"
):  # token-head softmax per sequence, for the span check
    d = pickle.load(open(seqs_path, "rb"))
    run(d["seqs"][0])
    t0 = time.time()
    probs = []
    for ids in d["seqs"]:
        _, tok = run(ids)
        e = np.exp(tok - tok.max(-1, keepdims=True))
        probs.append((e / e.sum(-1, keepdims=True)).astype(np.float32))
    pickle.dump(probs, open(out_path, "wb"))
    print(f"{len(probs)} sequences, token probs in {time.time() - t0:.0f}s")
    sys.exit(0)


d = pickle.load(open(seqs_path, "rb"))
nrow = len(d["id"])
res = {
    "p512": np.full(nrow, np.nan),
    "inv512": np.full(nrow, np.nan),
    "pwin": np.full(nrow, -1.0),
    "p100": np.full(nrow, np.nan),
}
run(d["seqs"][0])  # warm-up
dev.sync()
t0, ntok = time.time(), 0
for (i, kind, wi), ids in zip(d["jobs"], d["seqs"]):
    doc, tok = run(ids)
    ntok += len(ids)
    p, inv = float(sig(doc[0])), float(sig(doc[1]))
    if kind == "win":
        res["pwin"][i] = max(res["pwin"][i], p)
        if wi == 0:
            res["p512"][i], res["inv512"][i] = p, inv
    else:
        res["p100"][i] = p
dt = time.time() - t0
print(
    f"{len(d['seqs'])} sequences, {ntok} tokens in {dt:.1f}s = {ntok / dt:.0f} tok/s (tok head out {tok.shape})"
)
pd.DataFrame({"id": d["id"], "label": d["label"], **res}).to_parquet(
    out_path, index=False
)
