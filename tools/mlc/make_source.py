# ruff: noqa: SIM115  (one-shot script: files are read or written once)
"""The MLC source folder for a merged run: the merged HF checkpoint (symlinked), our heads renamed to the names the
patched model expects (`authentic.*`, see patch_heads.py), and a `model.safetensors.index.json` covering both.

  python make_source.py <merged dir from merge_lora.py> <out dir>
"""

import json
import os
import struct
import sys

merged, out = sys.argv[1:3]
RENAME = {
    "attn.weight": "attn_weight",
    "attn.bias": "attn_bias",
    "doc.weight": "doc_weight",
    "doc.bias": "doc_bias",
    "tok.layers.0.weight": "tok0_weight",
    "tok.layers.0.bias": "tok0_bias",
    "tok.layers.2.weight": "tok2_weight",
    "tok.layers.2.bias": "tok2_bias",
}


def header(path):
    f = open(path, "rb")
    (n,) = struct.unpack("<Q", f.read(8))
    return f, n, json.loads(f.read(n))


os.makedirs(out, exist_ok=True)
for fn in os.listdir(merged):
    if fn != "heads.safetensors":
        dst = os.path.join(out, fn)
        if not os.path.lexists(dst):
            os.symlink(os.path.abspath(os.path.join(merged, fn)), dst)

f, n, h = header(os.path.join(merged, "heads.safetensors"))
meta, blobs, off = {}, [], 0
for old, new in RENAME.items():
    m = h[old]
    s, e = m["data_offsets"]
    f.seek(8 + n + s)
    b = f.read(e - s)
    meta["authentic." + new] = {
        "dtype": m["dtype"],
        "shape": m["shape"],
        "data_offsets": [off, off + len(b)],
    }
    blobs.append(b)
    off += len(b)
hj = json.dumps(meta).encode()
hj += b" " * (-len(hj) % 8)
with open(os.path.join(out, "authentic-heads.safetensors"), "wb") as g:
    g.write(struct.pack("<Q", len(hj)))
    g.write(hj)
    for b in blobs:
        g.write(b)

_, _, mh = header(os.path.join(merged, "model.safetensors"))
wm = {k: "model.safetensors" for k in mh if k != "__metadata__"}
wm.update({k: "authentic-heads.safetensors" for k in meta})
with open(os.path.join(out, "model.safetensors.index.json"), "w") as g:
    json.dump({"metadata": {}, "weight_map": wm}, g)
print(f"{out}: {len(wm)} tensors ({len(meta)} heads)")
