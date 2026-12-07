"""Edit chains: training-pool human documents edited by AI several times in a row.

    uv run python -m authentic.data.chains generate [--limit N] [--workers 4]
    uv run python -m authentic.data.chains status

OpAI-Bench showed v1-j missing documents that AI rewrote step by step: 41% flagged after eight edits, with 99% of
characters AI-written. Training polishes a human document once. This pool
chains `STEPS` edits from the training edit taxonomy (`authentic.data.styles`), each on the last step's output, so
every step's text is a candidate row whose share of changed words grows along the chain.

A separate pool: nothing here enters training until a run says so. Claude goes through the subscription CLI. Opus
is held out of training (it writes test splices), so the rewriters are Sonnet and Haiku.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from authentic import DATA_DIR
from authentic.data import gates, styles
from authentic.data.backends import GenerationError, claude_cli
from authentic.data.workdocs import scrub_emails

OUT = DATA_DIR / "gen" / "chains"
HUMANS = DATA_DIR / "gen" / "worktrain" / "humans.parquet"
SEED = 20261205
STEPS = 4
VOLUME = {"train": 1000, "val": 150}
WORDS = (100, 900)
REWRITERS = ("claude-sonnet-5-5", "claude-haiku-5-5")


def select() -> pd.DataFrame:
    """Humans to chain: `VOLUME` per split, 100-900 words, drawn by `SEED`. Each gets a rewriter by hash."""
    h = pd.read_parquet(HUMANS)
    h = h[h.n_words.between(*WORDS)]
    rng = np.random.default_rng(SEED)
    parts = [
        h[h.split == s].iloc[rng.permutation((h.split == s).sum())[:n]]
        for s, n in VOLUME.items()
    ]
    out = pd.concat(parts, ignore_index=True)
    out["rewriter"] = [
        REWRITERS[styles._hash("chain-rewriter", d) % len(REWRITERS)]
        for d in out.doc_id
    ]
    return out


def step_edit(doc_id: str, split: str, step: int) -> dict:
    """The edit for one step: an edit type and phrasing from `split`, stable per (document, step)."""
    return styles.pick_edit(f"{doc_id}:chain{step}", split)


def chain(h, call) -> list[dict]:
    """Run one document's chain. Stops at the first step that fails a gate other than `unchanged`, and records that
    step too."""
    recs, text = [], h.text
    for step in range(1, STEPS + 1):
        edit = step_edit(h.doc_id, h.split, step)
        prompt = styles.edit_prompt(edit, h.kind, text, f"{h.doc_id}:chain{step}")
        res = call(prompt, h.rewriter)
        out = gates.clean(scrub_emails(res["raw"], h.text))
        drop = gates.reasons(out, text, "polish")
        recs.append(
            {
                "human_doc_id": h.doc_id,
                "split": h.split,
                "group": h.group,
                "kind": h.kind,
                "rewriter": h.rewriter,
                "step": step,
                "edit_type": edit["type"],
                "edit_prompt": edit["id"],
                "prompt": prompt,
                "text": out,
                "raw": res["raw"],
                "usage": res["usage"],
                "drop": drop,
                "change_step": gates.change(text, out),
                "change_total": gates.change(h.text, out),
            }
        )
        # A step that barely changes its input (an AI polishing its own output) is recorded and the chain goes on.
        if set(drop) - {"unchanged"}:
            break
        text = out
    return recs


def generate(limit: int | None = None, workers: int = 4) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    src = select()
    path = OUT / "chains.jsonl"
    done = set()
    if path.exists():
        done = {
            json.loads(ln)["human_doc_id"] for ln in path.read_text().splitlines() if ln
        }
    todo = src[~src.doc_id.isin(done)]
    if limit is not None:
        todo = todo.head(max(0, limit - len(done)))
    print(f"[chains] {len(todo)} chains to run ({len(done)} done)", flush=True)
    lock, t0, n_ok, n_err, stop = threading.Lock(), time.time(), 0, 0, False

    def run(h):
        if stop:
            return h, []
        return h, chain(h, lambda p, m: claude_cli(p, m))

    with path.open("a") as f, ThreadPoolExecutor(workers) as ex:
        futures = [ex.submit(run, h) for h in todo.itertuples()]
        for fut in as_completed(futures):
            try:
                _, recs = fut.result()
            except CancelledError:
                continue
            except GenerationError as e:
                n_err += 1
                print(f"[chains] error: {e}", flush=True)
                if n_err >= 3 and n_ok == 0 or n_err >= 10 or "usage" in str(e).lower():
                    print("[chains] stopping", flush=True)
                    stop = True
                    for other in futures:
                        other.cancel()
                continue
            if not recs:
                continue
            # A chain is written whole, so a rerun never resumes one halfway.
            with lock:
                f.write("".join(json.dumps(r) + "\n" for r in recs))
                f.flush()
            n_ok += 1
            if n_ok % 20 == 0:
                print(
                    f"[chains] {n_ok}/{len(todo)} ({n_ok / (time.time() - t0) * 60:.1f} chains/min)",
                    flush=True,
                )
    print(f"[chains] done: {n_ok} chains written, {n_err} errors")


def load() -> pd.DataFrame:
    p = OUT / "chains.jsonl"
    return pd.DataFrame(
        [json.loads(ln) for ln in p.read_text().splitlines() if ln]
        if p.exists()
        else []
    )


def status() -> None:
    d = load()
    if d.empty:
        print("no chains yet")
        return
    d["keep"] = d["drop"].str.len() == 0
    print(
        f"{d.human_doc_id.nunique()} chains, {len(d)} steps, {d.keep.mean():.1%} kept"
    )
    print(d[d.keep].groupby("step").change_total.describe().round(3))
    print(d.groupby(["split", "rewriter"]).human_doc_id.nunique())
    drops = d[~d.keep]["drop"].explode().value_counts()
    if len(drops):
        print(drops)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--limit", type=int)
    g.add_argument("--workers", type=int, default=4)
    sub.add_parser("status")
    a = p.parse_args()
    if a.cmd == "generate":
        generate(a.limit, a.workers)
    else:
        status()


if __name__ == "__main__":
    main()
