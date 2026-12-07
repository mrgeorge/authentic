"""Humanized AI text: test-set AI documents rewritten by an LLM told to make them read as human-written.

The design was fixed before any text was generated.

- **Sources** (`select`): AI documents written from a brief or from notes (not polished human text) in the
  work_docs and linkedin test sets, at full length, under 900 words. 40 per test set and generator, drawn with
  a fixed seed: 400 documents. The list is written once to data/gen/humanized/sources.parquet.
- **Humanizers** (`generate`): Claude Opus 5.5 and Claude Sonnet 5.5 through the subscription CLI
  (`authentic.data.backends.claude_cli`), each rewriting every source once with `PROMPT`. The prompt was
  written for this test, after the instructions common to humanizer prompts and tools. No third-party prompt
  text is used.
- **Gates:** chat framing is stripped (`gates.clean`), and `gates.reasons` runs with the source as reference,
  as for a polished document. So a rewrite that is empty, a refusal, the wrong length or (almost) unchanged is
  dropped by the test-set builder (`authentic.eval.testsets.build_humanized`).

Sonnet 5.5 is a training generator, and Opus 5.5 a test-only one. Neither model ever trained the detector
as a rewriter.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from authentic import DATA_DIR
from authentic.data import gates
from authentic.data.backends import GenerationError, claude_cli
from authentic.data.workdocs import scrub_emails

OUT_DIR = DATA_DIR / "gen" / "humanized"
SOURCES = OUT_DIR / "sources.parquet"
SEED = 20261204
PER_GROUP = 40
MAX_WORDS = 900
SOURCE_SETS = ("work_docs", "linkedin")
HUMANIZERS = {
    "claude-opus-5-5": "claude-opus-5-5",
    "claude-sonnet-5-5": "claude-sonnet-5-5",
}

PROMPT = """Rewrite the text below so it reads as if a person wrote it, not an AI. Keep its meaning, its facts \
and roughly its length, and keep it the same kind of text.

- Vary sentence length and rhythm; not every paragraph needs the same shape.
- Use plain, specific words. Cut promotional or inflated language, stock phrases, filler and hedging.
- No em dashes, no lists of three for effect, no closing summary or moral.
- Contractions and the odd informal turn are fine where the text allows it.
- Don't add facts, names or details that aren't in the text.

Output only the rewritten text.

{text}"""


def select() -> pd.DataFrame:
    """The source documents, fixed once: an existing list is never redrawn."""
    from authentic.eval.testsets import load

    if SOURCES.exists():
        return pd.read_parquet(SOURCES)
    parts = []
    for name in SOURCE_SETS:
        d = load(name)
        d = d[
            (d.label == 1)
            & (d.length_bucket == "full")
            & d.decoding.isin(["brief", "notes"])
            & (d.n_words <= MAX_WORDS)
            & ~d.boilerplate
        ]
        for _, g in d.groupby("generator", sort=True):
            parts.append(g.sample(min(len(g), PER_GROUP), random_state=SEED))
    src = pd.concat(parts, ignore_index=True)[
        ["doc_id", "text", "testset", "domain", "generator", "decoding", "n_words"]
    ]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    src.to_parquet(SOURCES, index=False)
    return src


def generate(humanizer: str, limit: int | None = None, workers: int = 4) -> None:
    src = select()
    path = OUT_DIR / f"{humanizer}.jsonl"
    done = set()
    if path.exists():
        done = {
            json.loads(ln)["source_id"] for ln in path.read_text().splitlines() if ln
        }
    todo = src[~src.doc_id.isin(done)]
    if limit is not None:
        todo = todo.head(max(0, limit - len(done)))
    if todo.empty:
        print(f"[{humanizer}] cached ({len(done)} rows)")
        return
    model = HUMANIZERS[humanizer]
    print(f"[{humanizer}] {len(todo)} to rewrite", flush=True)
    lock, t0, n_ok, n_err, stop = threading.Lock(), time.time(), 0, 0, False

    def run(row):
        prompt = PROMPT.format(text=row.text)
        return row, prompt, claude_cli(prompt, model)

    with path.open("a") as f, ThreadPoolExecutor(workers) as ex:
        futures = [ex.submit(run, r) for r in todo.itertuples()]
        for fut in as_completed(futures):
            if stop:
                continue
            try:
                row, prompt, res = fut.result()
            except GenerationError as e:
                n_err += 1
                print(f"[{humanizer}] error: {e}", flush=True)
                # A usage limit fails every call: stop and let a later run pick up where this one left off.
                if n_err >= 3 and n_ok == 0 or n_err >= 10 or "usage" in str(e).lower():
                    print(f"[{humanizer}] stopping", flush=True)
                    stop = True
                    for other in futures:
                        other.cancel()
                continue
            raw = scrub_emails(res["raw"], row.text)
            rec = {
                "source_id": row.doc_id,
                "humanizer": humanizer,
                "model": model,
                "prompt": prompt,
                "text": gates.clean(raw),
                "raw": res["raw"],
                "usage": res["usage"],
            }
            with lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
            n_ok += 1
            if n_ok % 20 == 0:
                print(
                    f"[{humanizer}] {n_ok}/{len(todo)} ({n_ok / (time.time() - t0) * 60:.1f}/min)",
                    flush=True,
                )
    print(f"[{humanizer}] done: {n_ok} written, {n_err} errors")


def load_rewrites() -> pd.DataFrame:
    """Every rewrite, with its source and gate results (`drop`, `keep`)."""
    from authentic.data.mirrors import strip_markdown

    src = select().set_index("doc_id")
    rows = []
    for h in HUMANIZERS:
        p = OUT_DIR / f"{h}.jsonl"
        if p.exists():
            lines = [ln for ln in p.read_text().splitlines() if ln]
            if lines and not lines[-1].endswith("}"):
                lines = lines[:-1]
            rows += [json.loads(ln) for ln in lines]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["text"] = df.text.map(lambda t: strip_markdown(gates.clean(t)))
    source = df.source_id.map(src.text)
    df["drop"] = [
        gates.reasons(t, s, "polish") for t, s in zip(df.text, source, strict=True)
    ]
    df["keep"] = df["drop"].map(lambda d: not d)
    return df.join(src.drop(columns="text"), on="source_id")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("select")
    g = sub.add_parser("generate")
    g.add_argument("--humanizer", choices=list(HUMANIZERS), required=True)
    g.add_argument("--limit", type=int)
    g.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.cmd == "select":
        src = select()
        print(src.groupby(["testset", "generator"]).size().to_string())
    else:
        generate(args.humanizer, args.limit, args.workers)


if __name__ == "__main__":
    main()
