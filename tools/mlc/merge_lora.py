"""Merge an MLX LoRA run (runs/models/<run>/weights.safetensors) into the HF Qwen3.5-2B-Base checkpoint.

MLX LoRA: y = W x + scale * (x @ A) @ B, with A [in, r], B [r, out], W [out, in], so W' = W + scale * (A @ B).T.
Merged linears are written as F32, everything else as stored. Also writes heads.safetensors (attn, doc, token
head) for scoring on the engine's hidden states."""

import json
import os
import shutil
import struct
import sys

import numpy as np

run_dir, base_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
SCALE = (
    2.0  # train.load_backbone: linear_to_lora_layers(..., {"rank": r, "scale": 2.0})
)


def read(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    return h, mm, 8 + n


def arr(h, mm, base, k):
    m = h[k]
    s, e = m["data_offsets"]
    raw = mm[base + s : base + e]
    if m["dtype"] == "BF16":
        return (
            (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16)
            .view(np.float32)
            .reshape(m["shape"])
        )
    if m["dtype"] == "F32":
        return np.frombuffer(raw, np.float32).reshape(m["shape"])
    raise ValueError(m["dtype"])


def write(path, tensors):
    """tensors: {name: (dtype_str, shape, bytes)}"""
    header, off = {}, 0
    for k, (dt, shape, b) in tensors.items():
        header[k] = {
            "dtype": dt,
            "shape": list(shape),
            "data_offsets": [off, off + len(b)],
        }
        off += len(b)
    hb = json.dumps(header).encode()
    hb += b" " * (-len(hb) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for _, _, b in tensors.values():
            f.write(b)


wh, wmm, wbase = read(os.path.join(run_dir, "weights.safetensors"))
st = [f for f in os.listdir(base_dir) if f.endswith(".safetensors")]
assert len(st) == 1, st
bh, bmm, bbase = read(os.path.join(base_dir, st[0]))

lora = {}
for k in wh:
    if k.startswith("lm.language_model.model.layers.") and k.endswith(".lora_a"):
        mod = k[len("lm.language_model.model.") : -len(".lora_a")]
        lora["model.language_model." + mod + ".weight"] = (
            arr(wh, wmm, wbase, k),
            arr(wh, wmm, wbase, k[:-1] + "b"),
        )
missing = [k for k in lora if k not in bh]
assert not missing, missing[:5]

os.makedirs(out, exist_ok=True)
tensors = {}
for k, m in bh.items():
    s, e = m["data_offsets"]
    if k in lora:
        a, b = lora[k]
        w = arr(bh, bmm, bbase, k)
        assert w.shape == (b.shape[1], a.shape[0]), (k, w.shape, a.shape, b.shape)
        merged = (w + SCALE * (a @ b).T).astype(np.float32)
        tensors[k] = ("F32", w.shape, merged.tobytes())
    else:
        tensors[k] = (m["dtype"], m["shape"], bytes(bmm[bbase + s : bbase + e]))
write(os.path.join(out, "model.safetensors"), tensors)
for fn in os.listdir(base_dir):
    if (
        fn.endswith(".json")
        and fn != "model.safetensors.index.json"
        or fn in ("merges.txt",)
    ):
        shutil.copy(os.path.join(base_dir, fn), out)

heads = {
    k: ("F32", wh[k]["shape"], arr(wh, wmm, wbase, k).astype(np.float32).tobytes())
    for k in wh
    if not k.startswith("lm.")
}
write(os.path.join(out, "heads.safetensors"), heads)
print(f"merged {len(lora)} linears; heads: {sorted(heads)}")
