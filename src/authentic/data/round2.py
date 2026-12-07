"""Second training-generation round: splices, more polished drafts, short posts (docs/data.md).

    uv run python -m authentic.data.round2 assign                     # -> data/gen/worktrain2/tasks.parquet
    uv run python -m authentic.data.round2 generate --model claude-haiku-5-5 [--workflow splice] [--limit N]
    uv run python -m authentic.data.round2 status

Tasks are fixed once (`assign`), one per (generator, workflow, human document), on training-pool humans
(data/gen/worktrain/humans.parquet), so a generation's split and group are its human's. Round 1 kept one AI row per
human; here a human can also have a second polish, a splice or a short post, so row ids carry the workflow.

- `polish`  as in round 1 (edit taxonomy, training or validation phrasings), on humans round 1 never polished.
- `splice`  the model writes a passage into the human document without seeing what was there: it replaces 1-4
            sentences (60%), inserts 1-3 new ones at a sentence boundary (20%), or finishes the document from two
            thirds of the way in (20%). Every inserted word is AI-generated; every kept word is human. The record
            keeps the assembled text and the inserted span's character offsets in it.
- `short`   a 75-150-word post or email from a round-1 brief, the product's length floor.

Claude goes through the subscription CLI (`claude_cli`), Gemini through the paid API, Gemma and Ministral locally
(MLX: only while no training run holds the GPU). Every row is scrubbed of email addresses its human didn't have,
since the CLI puts the account's email in context.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from authentic import DATA_DIR
from authentic.data import gates, styles, workdocs
from authentic.data.backends import (
    BACKENDS,
    QUOTAS,
    GenerationError,
    Ledger,
    QuotaExhausted,
)
from authentic.data.splits import OVERLAP_MIN, test_overlap

OUT = DATA_DIR / "gen" / "worktrain2"
# Test splices: test-pool humans, written only by generators that never train (held-out GPT family, and Opus). Kept
# apart from OUT so `load()` and the training set never see them.
OUT_TEST = DATA_DIR / "gen" / "worktest2"
TEST_VOLUME = {"gpt-6.1-sol": 240, "claude-opus-5-5": 240}
SEED = 20261124
MARK = "[YOUR TEXT HERE]"
SHORT_KINDS = (
    "LinkedIn post",
    "work email",
    "professional blog post",
    "company announcement",
)
SPLICE_MIN_WORDS = 150
# (workflow, split): {generator: count}
VOLUME = {
    ("polish", "train"): {"claude-sonnet-5-5": 1500, "claude-haiku-5-5": 1500, "gemini-3.6-flash": 1500,
                          "gemma4-26b": 750, "ministral3-14b": 750},
    ("polish", "val"): {g: 100 for g in workdocs.TRAIN_GENERATORS},
    ("splice", "train"): {"claude-sonnet-5-5": 1000, "claude-haiku-5-5": 1000, "gemini-3.6-flash": 1000,
                          "gemma4-26b": 500, "ministral3-14b": 500},
    ("splice", "val"): {g: 80 for g in workdocs.TRAIN_GENERATORS},
    ("short", "train"): {"claude-haiku-5-5": 750, "gemini-3.6-flash": 750, "gemma4-26b": 750, "ministral3-14b": 750},
    ("short", "val"): {"claude-haiku-5-5": 75, "gemini-3.6-flash": 75, "gemma4-26b": 75, "ministral3-14b": 75},
}  # fmt: skip
_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])")
_ABBREV = re.compile(
    r"(?:[A-Za-z]\.)+|(?:Mr|Mrs|Ms|Dr|Prof|Inc|Co|Corp|Ltd|Jr|Sr|St|No|vs|etc|approx|Jan|Feb|Mar|"
    r"Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.",
    re.IGNORECASE,
)


def _rng(*parts: str) -> np.random.Generator:
    return np.random.default_rng(
        int(hashlib.sha256(":".join(parts).encode()).hexdigest()[:12], 16)
    )


def sentences(text: str) -> list[tuple[int, int]]:
    """[start, end) character spans of the sentences of `text` (whitespace between them excluded)."""
    out, start = [], 0
    for m in _SENTENCE_END.finditer(text):
        last = (
            text[start : m.start()].rsplit(None, 1)[-1]
            if text[start : m.start()].strip()
            else ""
        )
        if _ABBREV.fullmatch(
            last.lstrip("\"'([")
        ):  # "N.Y. (SEPTEMBER", "Dr. Lee": not a sentence end
            continue
        out.append(
            (start, m.start() + len(m.group(0)) - len(m.group(0).lstrip("\"')]")))
        )
        start = m.end()
    out.append((start, len(text.rstrip())))
    return [(s, e) for s, e in out if e > s]


def plan_splice(text: str, task_id: str) -> dict | None:
    """Where the passage goes: mode, the character range of `text` it replaces (empty for an insert), and how
    many words to ask for. None if the document has too few sentences."""
    sent = sentences(text)
    if len(sent) < 6:
        return None
    rng = _rng(task_id, "splice")
    mode = rng.choice(["replace", "insert", "continue"], p=[0.6, 0.2, 0.2])
    if mode == "continue":
        i = round(len(sent) * 2 / 3)
        start = sent[i][0]
        return {
            "mode": "continue",
            "start": start,
            "end": len(text),
            "words": len(text[start:].split()),
        }
    n = int(rng.integers(1, 5 if mode == "replace" else 4))
    i = int(
        rng.integers(1, len(sent) - n)
    )  # never the first sentence, always some text after
    start = sent[i][0]
    if mode == "insert":
        words = sum(
            len(text[s:e].split()) for s, e in sent[i : i + n]
        )  # as long as the sentences it sits before
        return {"mode": "insert", "start": start, "end": start, "words": words}
    end = sent[i + n - 1][1]
    return {
        "mode": "replace",
        "start": start,
        "end": end,
        "words": len(text[start:end].split()),
    }


def splice_prompt(kind: str, text: str, plan: dict) -> str:
    n = (
        workdocs._round_words(plan["words"])
        if plan["words"] >= 50
        else max(10, round(plan["words"] / 10) * 10)
    )
    if plan["mode"] == "continue":
        return (
            f"Here's the start of a {kind} I'm writing. Finish it in the same voice, about {n} more words. "
            f"Output only the continuation.\n\n{text[: plan['start']].rstrip()}"
        )
    before, after = text[: plan["start"]].rstrip(), text[plan["end"] :].lstrip()
    return (
        f"Here's a {kind} I'm working on. Write the part that goes where it says {MARK}: about {n} words that fit "
        f"what comes before and after, in the same voice. Output only the new text.\n\n{before} {MARK} {after}"
    )


def assemble(text: str, plan: dict, passage: str) -> tuple[str, int, int]:
    """The document with the passage in place, and the passage's [start, end) in it."""
    before, after = text[: plan["start"]].rstrip(), text[plan["end"] :].lstrip()
    passage = " ".join(passage.split())
    start = len(before) + 1
    joined = f"{before} {passage}" + (f" {after}" if after else "")
    return joined, start, start + len(passage)


def short_prompt(kind: str, brief: dict, n: int) -> str:
    points = "\n".join(f"- {p}" for p in brief["key_points"][:3])
    audience = brief["audience"].strip().rstrip(".")
    return (
        f"Write a short {kind} for {audience}. Goal: {brief['topic']}\n\nPoints:\n{points}\n\n"
        f"Tone: {brief['tone']}. Keep it to about {n} words. Output only the text itself."
    )


# ------------------------------------------------------------------------------------------- tasks


def assign() -> pd.DataFrame:
    humans = pd.read_parquet(workdocs.POOLS["train"] / "humans.parquet")
    humans = humans[test_overlap(humans.text) < OVERLAP_MIN]
    polished = set()  # humans round 1 actually polished
    for p in workdocs.POOLS["train"].glob("*.jsonl"):
        if p.name != "briefs.jsonl":
            polished |= {
                r["human_doc_id"]
                for r in map(json.loads, p.read_text().splitlines())
                if r.get("workflow") == "polish"
            }
    briefs = set(workdocs.load_briefs("train").human_doc_id)
    rng = np.random.default_rng(SEED)
    used: set[str] = set()
    tasks = []
    for (wf, split), per in VOLUME.items():
        pool = humans[(humans.split == split) & ~humans.doc_id.isin(used)]
        if wf == "polish":
            pool = pool[~pool.doc_id.isin(polished)]
        elif wf == "splice":
            pool = pool[pool.n_words >= SPLICE_MIN_WORDS]
            pool = pool[
                [
                    plan_splice(t, f"splice:{d}") is not None
                    for t, d in zip(pool.text, pool.doc_id)
                ]
            ]
        else:
            pool = pool[pool.kind.isin(SHORT_KINDS) & pool.doc_id.isin(briefs)]
        need = sum(per.values())
        if len(pool) < need:
            raise SystemExit(f"{wf}/{split}: {len(pool)} humans for {need} tasks")
        pick = pool.iloc[rng.permutation(len(pool))[:need]]
        gens = [g for g, k in per.items() for _ in range(k)]
        tasks.append(
            pd.DataFrame(
                {
                    "human_doc_id": pick.doc_id.values,
                    "workflow": wf,
                    "split": split,
                    "generator": gens,
                }
            )
        )
        used |= set(pick.doc_id)
    t = pd.concat(tasks, ignore_index=True)
    t["task_id"] = t.workflow + ":" + t.human_doc_id
    assert t.task_id.is_unique
    return t


def assign_test() -> pd.DataFrame:
    """One splice task per test-pool human long enough to splice, split between the test-only generators."""
    humans = pd.read_parquet(workdocs.POOLS["test"] / "humans.parquet")
    pool = humans[humans.n_words >= SPLICE_MIN_WORDS]
    pool = pool[
        [
            plan_splice(t, f"splice:{d}") is not None
            for t, d in zip(pool.text, pool.doc_id)
        ]
    ]
    need = sum(TEST_VOLUME.values())
    if len(pool) < need:
        raise SystemExit(f"splice/test: {len(pool)} humans for {need} tasks")
    pick = pool.iloc[np.random.default_rng(SEED + 1).permutation(len(pool))[:need]]
    t = pd.DataFrame(
        {
            "human_doc_id": pick.doc_id.values,
            "workflow": "splice",
            "split": "test",
            "generator": [g for g, k in TEST_VOLUME.items() for _ in range(k)],
        }
    )
    t["task_id"] = t.workflow + ":" + t.human_doc_id
    assert t.task_id.is_unique
    assert not {workdocs.GENERATORS[g]["family"] for g in TEST_VOLUME} & {
        workdocs.GENERATORS[g]["family"] for g in workdocs.TRAIN_GENERATORS
    } - {"claude"}, "only Opus may share a family with training generators"
    return t


def build_task(h, task, brief: dict | None) -> tuple[str, dict]:
    """(prompt, meta) for one task; meta is stored with the row."""
    style, style_text = styles.pick_style(f"{task.task_id}")
    meta = {"style": style}
    if task.workflow == "polish":
        edit = styles.pick_edit(h.doc_id, h.split)
        prompt = styles.edit_prompt(edit, h.kind, h.text, h.doc_id)
        meta |= {"edit_type": edit["type"], "edit_prompt": edit["id"]}
    elif task.workflow == "splice":
        plan = plan_splice(h.text, task.task_id)
        prompt, meta = (
            splice_prompt(h.kind, h.text, plan),
            {"style": "plain", "splice": plan},
        )
        style_text = ""  # the surrounding text sets the voice
    else:
        n = int(_rng(task.task_id, "short").choice([75, 100, 125, 150]))
        prompt = short_prompt(h.kind, brief, n)
        meta |= {"target_words": n}
    return styles.with_style(prompt, style_text) if style_text else prompt, meta


def generate(
    generator: str,
    workflow: str | None = None,
    limit: int | None = None,
    workers: int = 2,
    quota_overrides: dict | None = None,
    pool: str = "train",
) -> None:
    """`pool="test"` writes test splices (OUT_TEST) from test-pool humans with the generator's test backend."""
    from authentic.data.mirrors import _final_text

    cfg = dict(workdocs.GENERATORS[generator])
    if pool == "train":
        cfg["opts"] = {**cfg.get("opts", {}), **cfg.get("train_opts", {})}
        cfg["backend"] = cfg.get("train_backend", cfg["backend"])
    cfg.setdefault("opts", {})
    out_dir = OUT if pool == "train" else OUT_TEST
    backend = BACKENDS[cfg["backend"]]
    quota = QUOTAS.get(cfg.get("quota", ""))
    if quota and quota_overrides:
        quota = type(quota)(
            **{
                **quota.__dict__,
                **{k: v for k, v in quota_overrides.items() if v is not None},
            }
        )
    opts = dict(cfg["opts"])
    if cfg["backend"] == "mlx":
        opts["slots"] = workers
    elif quota:
        workers = 1
    ledger = Ledger()
    tasks = pd.read_parquet(out_dir / "tasks.parquet")
    tasks = tasks[
        (tasks.generator == generator)
        & ((tasks.workflow == workflow) if workflow else True)
    ]
    humans = pd.read_parquet(workdocs.POOLS[pool] / "humans.parquet").set_index(
        "doc_id", drop=False
    )
    if "split" not in humans:
        humans["split"] = pool
    briefs = (
        {b["human_doc_id"]: b for b in workdocs.load_briefs("train").to_dict("records")}
        if pool == "train"
        else {}
    )
    path = out_dir / f"{generator}.jsonl"
    done = (
        {json.loads(ln)["task_id"] for ln in path.read_text().splitlines() if ln}
        if path.exists()
        else set()
    )
    todo = tasks[~tasks.task_id.isin(done)]
    if limit is not None:
        todo = todo.groupby("workflow", group_keys=False).head(limit)
    print(f"[{generator}] {len(todo)} to write ({len(done)} done)", flush=True)
    if todo.empty:
        return

    def call(prompt: str, n_words: int):
        mot = workdocs.max_output_tokens(n_words, cfg)
        if quota:
            ledger.reserve(quota, est_tokens=len(prompt) // 3 + mot)
        res = backend(prompt, cfg["model"], max_output_tokens=mot, **opts)
        if quota:
            ledger.record(quota, res["tokens"], cfg["model"])
        return res

    def run(task):
        h = humans.loc[task.human_doc_id]
        prompt, meta = build_task(h, task, briefs.get(task.human_doc_id))
        n = meta.get("splice", {}).get("words") or meta.get("target_words") or h.n_words
        res = call(prompt, n)
        if workdocs._new_email(res["raw"], h.text):
            res = call(prompt, n)
        return task, h, prompt, meta, res

    lock, n_ok, n_err, stop, t0 = threading.Lock(), 0, 0, False, time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f, ThreadPoolExecutor(workers) as ex:
        futures = [ex.submit(run, t) for t in todo.itertuples()]
        for fut in as_completed(futures):
            if stop:
                continue
            try:
                task, h, prompt, meta, res = fut.result()
            except QuotaExhausted as e:
                print(f"[{generator}] quota reached: {e}", flush=True)
                stop = True
            except GenerationError as e:
                n_err += 1
                print(f"[{generator}] error: {e}", flush=True)
                if (quota and n_err >= 2) or (n_err >= 5 and n_ok == 0) or n_err >= 20:
                    print(
                        f"[{generator}] too many errors (usage limit?); stopping",
                        flush=True,
                    )
                    stop = True
            else:
                new_email = workdocs._new_email(res["raw"], h.text)
                raw = workdocs.scrub_emails(res["raw"], h.text)
                out = gates.clean(_final_text(raw))
                rec = {"task_id": task.task_id, "human_doc_id": task.human_doc_id, "generator": generator,
                       "model": cfg["model"], "backend": cfg["backend"], "workflow": task.workflow,
                       "opts": cfg["opts"] or None, **meta, "prompt": prompt, "raw": raw, "usage": res["usage"],
                       "new_email": new_email}  # fmt: skip
                if task.workflow == "splice":
                    rec["passage"] = out
                    rec["text"], rec["ai_start"], rec["ai_end"] = assemble(
                        h.text, meta["splice"], out
                    )
                else:
                    rec["text"] = out
                with lock:
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                n_ok += 1
                if n_ok % 20 == 0:
                    print(
                        f"[{generator}] {n_ok}/{len(todo)} ({n_ok / (time.time() - t0) * 60:.1f}/min)",
                        flush=True,
                    )
            if stop:
                for other in futures:
                    other.cancel()
    print(f"[{generator}] done: {n_ok} written, {n_err} errors", flush=True)


# --------------------------------------------------------------------------------------------- gates


def splice_reasons(rec: dict, human: str) -> list[str]:
    p, plan = rec["passage"], rec["splice"]
    out = []
    pw = gates.words(p)
    if not pw:
        return ["empty"]
    if (
        MARK.lower() in p.lower()
    ):  # line breaks are fine: `assemble` joins the passage into one line
        out.append("format")
    if gates._REFUSAL.search(p[:400]):
        out.append("refusal")
    if set(gates.EMAIL.findall(p)) - set(gates.EMAIL.findall(human)):
        out.append("new_email")
    if set(gates.PLACEHOLDER.findall(p)) - set(gates.PLACEHOLDER.findall(human)):
        out.append("placeholder")
    if (
        not gates.LENGTH_BAND[0]
        <= len(pw) / max(1, plan["words"])
        <= gates.LENGTH_BAND[1]
    ):
        out.append("length")
    if gates._ngrams(pw, 8) & gates._ngrams(
        gates.words(human), 8
    ):  # echoes its neighbours
        out.append("copy")
    return out


def load(pool: str = "train") -> pd.DataFrame:
    """Every round-2 row with `drop` (reasons) and `keep`; `pool="test"` loads the test splices instead."""
    rows = []
    for g in workdocs.GENERATORS:
        p = (OUT if pool == "train" else OUT_TEST) / f"{g}.jsonl"
        if p.exists():
            rows += [
                json.loads(ln) for ln in p.read_text().splitlines() if ln.endswith("}")
            ]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    humans = pd.read_parquet(
        workdocs.POOLS[pool] / "humans.parquet", columns=["doc_id", "text"]
    )
    human = df.human_doc_id.map(dict(zip(humans.doc_id, humans.text)))
    drop = []
    for rec, h in zip(df.to_dict("records"), human):
        if rec["workflow"] == "splice":
            d = splice_reasons(rec, h)
        elif rec["workflow"] == "polish":
            d = gates.reasons(rec["text"], h, "polish")
        else:  # a short post is written from a brief: judge its length against the target, not the human
            d = [r for r in gates.reasons(rec["text"], h, "short") if r != "length"]
            if not 0.5 <= len(gates.words(rec["text"])) / rec["target_words"] <= 2.0:
                d.append("length")
        drop.append(
            d + (["new_email"] if rec.get("new_email") and "new_email" not in d else [])
        )
    for i in np.flatnonzero(gates.near_duplicates(df.text.tolist())):
        drop[i] = [*drop[i], "duplicate"]
    # test humans are the test set, so the overlap check is for training humans only
    overlap = (
        dict(zip(humans.doc_id, test_overlap(humans.text) >= OVERLAP_MIN))
        if pool == "train"
        else {}
    )
    for i, d in enumerate(df.human_doc_id):
        if overlap.get(d):  # tasks excluded these, but the test set can grow
            drop[i] = [*drop[i], "test_overlap"]
    df["drop"], df["keep"] = drop, [not d for d in drop]
    # Involvement target: the share of words an edit changed, or the AI-written share of a splice.
    df["change"] = [
        gates.change(h, t) if w == "polish"
        else len(t[int(a) : int(b)].split()) / max(1, len(t.split())) if w == "splice"
        else np.nan
        for t, h, w, a, b in zip(df.text, human, df.workflow, df.get("ai_start", np.nan), df.get("ai_end", np.nan))
    ]  # fmt: skip
    # As round 1 (workdocs.load_generations); after the splice share, since it moves offsets.
    from authentic.data.mirrors import strip_markdown

    df["text"] = df.text.map(strip_markdown)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("assign")
    sub.add_parser("assign-test")
    g = sub.add_parser("generate")
    g.add_argument("--model", choices=tuple(workdocs.GENERATORS), required=True)
    g.add_argument("--pool", choices=("train", "test"), default="train")
    g.add_argument("--workflow", choices=("polish", "splice", "short"))
    g.add_argument("--limit", type=int, help="at most this many new rows per workflow")
    g.add_argument("--workers", type=int, default=2)
    g.add_argument("--daily-requests", type=int)
    g.add_argument("--rpm", type=int)
    st = sub.add_parser("status")
    st.add_argument("--pool", choices=("train", "test"), default="train")
    args = ap.parse_args()
    if args.cmd in ("assign", "assign-test"):
        out_dir = OUT if args.cmd == "assign" else OUT_TEST
        path = out_dir / "tasks.parquet"
        if path.exists():
            raise SystemExit(f"{path} exists: tasks are fixed once")
        out_dir.mkdir(parents=True, exist_ok=True)
        t = assign() if args.cmd == "assign" else assign_test()
        t.to_parquet(path, index=False)
        print(t.groupby(["workflow", "split", "generator"]).size().to_string())
    elif args.cmd == "generate":
        generate(
            args.model,
            args.workflow,
            args.limit,
            args.workers,
            {"daily_requests": args.daily_requests, "rpm": args.rpm},
            pool=args.pool,
        )
    else:
        out_dir = OUT if args.pool == "train" else OUT_TEST
        tasks = pd.read_parquet(out_dir / "tasks.parquet")
        df = load(args.pool)
        written = (
            df.groupby(["generator", "workflow"]).size()
            if len(df)
            else pd.Series(dtype=int)
        )
        print(
            pd.DataFrame(
                {
                    "tasks": tasks.groupby(["generator", "workflow"]).size(),
                    "written": written,
                }
            )
            .fillna(0)
            .astype(int)
            .to_string()
        )
        if len(df):
            print(
                "kept",
                int(df.keep.sum()),
                "of",
                len(df),
                dict(Counter(r for d in df["drop"] for r in d)),
            )


if __name__ == "__main__":
    main()
