# ruff: noqa: SIM115  (one-shot script: files are read or written once)
"""The MLC source folder for a surprisal-channel run (v1-j), with its LoRA left unmerged.

- the base Qwen3.5 checkpoint, symlinked (it is converted to 4 bits once and serves both passes);
- `authentic-heads.safetensors`: the heads, including s_tok and s_doc, named as patch_heads.py expects;
- `authentic-lora.safetensors`: each adapter as `<module>.<linear>_lora_a` [r, in] and `_lora_b` [out, r] (MLX's
  A and B transposed), under the names the MLC loader asks for (`model.language_model.layers.<i>...`);
- `authentic-model.json`: what patch_heads.py reads through `AUTHENTIC_MODEL` (LoRA layers, rank, scale), and
  what the extension's engine reads from the converted folder (the run, its text form, and later its threshold);
- a `model.safetensors.index.json` over all of it.

  python make_source_lora.py runs/models/v1-j <Qwen3.5-2B-Base HF dir> <out dir>
"""

import json
import os
import struct
import sys
from pathlib import Path

import numpy as np

run_dir, base_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
SCALE = (
    2.0  # train.load_backbone: linear_to_lora_layers(..., {"rank": r, "scale": 2.0})
)

HEADS = {
    "attn.weight": "attn_weight",
    "attn.bias": "attn_bias",
    "doc.weight": "doc_weight",
    "doc.bias": "doc_bias",
    "tok.layers.0.weight": "tok0_weight",
    "tok.layers.0.bias": "tok0_bias",
    "tok.layers.2.weight": "tok2_weight",
    "tok.layers.2.bias": "tok2_bias",
    "s_tok.layers.0.weight": "s_tok0_weight",
    "s_tok.layers.0.bias": "s_tok0_bias",
    "s_doc.layers.0.weight": "s_doc0_weight",
    "s_doc.layers.0.bias": "s_doc0_bias",
}
PREFIX = "lm.language_model.model.layers."


def header(path):
    f = open(path, "rb")
    (n,) = struct.unpack("<Q", f.read(8))
    h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return f, 8 + n, h


def write(path, tensors):
    """tensors: {name: (dtype, shape, bytes)}"""
    meta, off = {}, 0
    for k, (dt, shape, b) in tensors.items():
        meta[k] = {
            "dtype": dt,
            "shape": list(shape),
            "data_offsets": [off, off + len(b)],
        }
        off += len(b)
    hj = json.dumps(meta).encode()
    hj += b" " * (-len(hj) % 8)
    with open(path, "wb") as g:
        g.write(struct.pack("<Q", len(hj)))
        g.write(hj)
        for _, _, b in tensors.values():
            g.write(b)


cfg = json.loads((run_dir / "config.json").read_text())
assert cfg.get("surprisal"), (
    f"{run_dir} has no surprisal channel: use merge_lora.py and make_source.py"
)
f, base, h = header(run_dir / "weights.safetensors")


def raw(k):
    m = h[k]
    s, e = m["data_offsets"]
    f.seek(base + s)
    return m["dtype"], m["shape"], f.read(e - s)


def transposed(k):
    """MLX's A [in, r] and B [r, out] as [r, in] and [out, r]: nn.Linear's [out, in] layout. MLC's low-batch GEMV
    schedule only handles that one; on [in, out] it leaves the matmul half scheduled ("Memory verification
    failed ... directly accessed by host memory")."""
    dt, shape, b = raw(k)
    assert dt == "F32", (k, dt)
    t = np.ascontiguousarray(np.frombuffer(b, np.float32).reshape(shape).T)
    return dt, list(t.shape), t.tobytes()


heads = {"authentic." + new: raw(old) for old, new in HEADS.items()}
missing = [k for k in h if not k.startswith("lm.") and k not in HEADS]
assert not missing, f"heads this script doesn't know: {missing}"
lora, layers = {}, set()
for k in sorted(h):
    if k.startswith(PREFIX) and k.endswith((".lora_a", ".lora_b")):
        rest = k[len(PREFIX) :]  # "<i>.<parent>.<linear>.lora_a"
        i, parent, linear, ab = rest.split(".")
        layers.add(int(i))
        lora[f"model.language_model.layers.{i}.{parent}.{linear}_{ab}"] = transposed(k)
other = [k for k in h if k.startswith("lm.") and "lora" not in k]
assert not other, f"trained backbone tensors besides LoRA: {other[:3]}"
rank = {h[k]["shape"][1] for k in h if k.endswith(".lora_a")}
assert len(rank) == 1, rank

out.mkdir(parents=True, exist_ok=True)
st = [p for p in base_dir.iterdir() if p.suffix == ".safetensors"]
assert len(st) == 1, st
for p in base_dir.iterdir():
    if p.name != "model.safetensors.index.json" and (
        p.suffix in (".json", ".safetensors", ".txt", ".model")
    ):
        dst = out / p.name
        if not dst.exists():
            os.symlink(p.resolve(), dst)
write(out / "authentic-heads.safetensors", heads)
write(out / "authentic-lora.safetensors", lora)
model = {
    "run": run_dir.name,
    "git": cfg.get("git"),
    "normalize": "canon-3"
    if cfg.get("normalize") == "canon-2"
    else cfg.get("normalize"),  # canonical.INFERENCE
    "surprisal": True,
    "feature_scale": 5.0,  # train.FEATURE_SCALE
    "pool_mask": True,  # score_top takes a pooling bias, so the extension pads windows (patch_heads.py)
    "lora": {"layers": sorted(layers), "rank": rank.pop(), "scale": SCALE},
}
(out / "authentic-model.json").write_text(json.dumps(model, indent=1) + "\n")

_, _, bh = header(st[0])
wm = dict.fromkeys(bh, st[0].name)
wm.update(dict.fromkeys(heads, "authentic-heads.safetensors"))
wm.update(dict.fromkeys(lora, "authentic-lora.safetensors"))
(out / "model.safetensors.index.json").write_text(
    json.dumps({"metadata": {}, "weight_map": wm})
)
print(
    f"{out}: {len(heads)} head tensors, {len(lora) // 2} adapters on layers {min(layers)}-{max(layers)}"
)
