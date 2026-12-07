# ruff: noqa: SIM115  (one-shot script: files are read or written once)
"""Score raw texts with the native MLC build the way the extension's browser engine does (V1Backend's pipeline:
canon-3, tokens, 512-token windows every 384, P(AI) the highest window's, involvement the mean, spans from the
token head), and compare with the extension's results (extension/e2e/browser-engine.mjs).

  python score_texts.py <lib> <weights dir> <texts.json> <out.json> [browser.json]

Offsets in the output are code points (Python); the comparison converts the extension's UTF-16 offsets.
"""

import json
import sys

import numpy as np
import tvm
from tokenizers import Tokenizer
from tvm import relax
from tvm.contrib import tvmjs
from tvm_ffi import Shape as ShapeTuple

from authentic.data.canonical import canonical3
from authentic.server.backends import map_token_spans
from authentic.server.verdict import enough_signal

lib, wdir, texts_path, out_path = sys.argv[1:5]
browser_path = sys.argv[5] if len(sys.argv) > 5 else None
THRESHOLD = 0.67118  # v1-f, MLC q4f16_1: 1% FPR on validation

dev = tvm.device("metal")
ex = tvm.runtime.load_module(lib)
md = json.loads(relax.VirtualMachine(ex, tvm.cpu())["_metadata"]())
vm = relax.VirtualMachine(ex, dev).module
params, _ = tvmjs.load_tensor_cache(wdir, dev)
params = [params[p["name"]] for p in md["params"]]
tok = Tokenizer.from_file(f"{wdir}/tokenizer.json")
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
    e = reshape(
        embed(tvm.runtime.tensor(np.array(ids, "int32"), dev), params), S(1, n, 2048)
    )
    for st in (kv, rnn):
        add(st, 0)
        begin(st, S(0), S(n))
    out = score(e, kv, rnn, params)
    for st in (kv, rnn):
        end(st)
        remove(st, 0)
    return out[0].numpy()[0], out[1].numpy()[0]


def windows(n, size=512, stride=384):
    return (
        [(0, n)]
        if n <= size
        else [(s, s + size) for s in [*range(0, n - size, stride), n - size]]
    )


def score_text(raw):
    text = canonical3(raw)
    enc = tok.encode(text, add_special_tokens=False)
    n = len(enc.ids)
    total, count, ps, invs = np.zeros((n, 3)), np.zeros(n), [], []
    for s, e in windows(n):
        doc, t = run(enc.ids[s:e])
        ps.append(float(sig(doc[0])))
        invs.append(float(sig(doc[1])))
        p = np.exp(t - t.max(-1, keepdims=True))
        total[s:e] += p / p.sum(-1, keepdims=True)
        count[s:e] += 1
    probs = total / count[:, None]
    spans = map_token_spans(
        raw, canonical3, probs, np.array(enc.offsets, dtype=np.int64).reshape(-1, 2)
    )
    return {
        "p_ai": round(max(ps), 4),
        "involvement": round(float(np.mean(invs)), 4),
        "n_tokens": n,
        "spans": [s.model_dump() for s in spans],
    }


texts = json.load(open(texts_path))
out = []
for t in texts:
    if enough_signal(len(t["text"].split())):
        out.append({"id": t["id"], **score_text(t["text"])})
json.dump(out, open(out_path, "w"))
print(f"{len(out)} texts scored on Metal")


def char_classes(spans, u16_to_cp=None):
    """Character index (code points) -> span class; UTF-16 offsets are converted when a map is given."""
    lab = {}
    for s in spans:
        a, e = (
            (u16_to_cp[s["start"]], u16_to_cp[s["end"]])
            if u16_to_cp
            else (s["start"], s["end"])
        )
        lab.update(dict.fromkeys(range(a, e), s["cls"]))
    return lab


if browser_path:
    br = {r["id"]: r for r in json.load(open(browser_path))}
    raw = {t["id"]: t["text"] for t in texts}
    dp, di, agree, word_agree = [], [], 0, []
    for m in out:
        b = br[m["id"]]
        dp.append(abs(m["p_ai"] - b["p_ai"]))
        di.append(abs(m["involvement"] - b["involvement"]))
        agree += (m["p_ai"] > THRESHOLD) == (b["p_ai"] > THRESHOLD)
        # per character: the class each side's spans give it
        text = raw[m["id"]]
        cp = [0]
        for c in text:
            cp.append(cp[-1] + (2 if ord(c) > 0xFFFF else 1))
        u16_to_cp = {u: i for i, u in enumerate(cp)}

        wm, wb = char_classes(m["spans"]), char_classes(b["spans"], u16_to_cp)
        keys = set(wm) | set(wb)
        word_agree.append(
            np.mean([wm.get(k) == wb.get(k) for k in keys]) if keys else 1.0
        )
        print(
            f"  {m['id']:<12} tokens {m['n_tokens']:>4}  p metal {m['p_ai']:.4f} browser {b['p_ai']:.4f}  "
            f"inv {m['involvement']:.4f} / {b['involvement']:.4f}  span chars agree {word_agree[-1]:.3f}"
        )
    print(
        f"|dp| max {max(dp):.4f} mean {np.mean(dp):.4f}; |dinv| max {max(di):.4f}; same side of the threshold "
        f"{agree}/{len(out)}; span characters agreeing (mean) {np.mean(word_agree):.3f}"
    )
