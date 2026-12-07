"""Download raw evaluation sources from the Hugging Face Hub into data/raw/.

Sources (all public, ungated):
- RAID (MIT): liamdugan/raid, train split via the Hub's parquet conversion (~2.4 GB). The Hub only
  converted a prefix of the 11.8 GB train.csv ("partial-train"); testsets.build_raid reports coverage.
- WildAI-monthly (CC BY-NC-SA 4.0): pangram/WildAI-monthly (~475 MB). Random web documents
  2021-01..2026-08, labeled by Pangram 3.3.2. Non-commercial use only.
- AITDNA (CC BY-SA 4.0): UKPLab/AITDNA (~30 MB). Human-AI co-writing with recorded authorship.
"""

from __future__ import annotations

import argparse

from huggingface_hub import HfApi, hf_hub_download

from authentic import RAW_DIR

SOURCES = {
    "raid": {
        "repo_id": "liamdugan/raid",
        "revision": "refs/convert/parquet",
        "prefix": "raid/partial-train/",
    },
    "wildai_monthly": {
        "repo_id": "pangram/WildAI-monthly",
        "revision": "main",
        "prefix": "monthly_sample/",
    },
    "aitdna": {"repo_id": "UKPLab/AITDNA", "revision": "main", "prefix": ""},
}


def download(name: str) -> list[str]:
    spec = SOURCES[name]
    api = HfApi()
    files = [
        f
        for f in api.list_repo_files(
            spec["repo_id"], repo_type="dataset", revision=spec["revision"]
        )
        if f.startswith(spec["prefix"]) and f.endswith(".parquet")
    ]
    if not files:
        raise RuntimeError(
            f"{name}: no parquet files under {spec['prefix']!r} at {spec['revision']}"
        )
    out = []
    for f in sorted(files):
        path = hf_hub_download(
            spec["repo_id"],
            f,
            repo_type="dataset",
            revision=spec["revision"],
            local_dir=RAW_DIR / name,
        )
        print(f"[{name}] {path}", flush=True)
        out.append(path)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="*", default=list(SOURCES))
    args = p.parse_args()
    for n in args.names:
        download(n)


if __name__ == "__main__":
    main()
