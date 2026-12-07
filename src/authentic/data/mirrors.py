"""AI "mirrors" of short human social texts, generated locally with MLX.

    uv run python -m authentic.data.mirrors select              # pick human texts -> data/gen/mirrors/humans.parquet
    uv run python -m authentic.data.mirrors generate --model gemma4-26b

For each human text we ask a generator for a different text on the same topic, in the same register and at
about the same length. Paired this way, a detector can't win on topic or length; it has to tell authorship.

Human side: pre-ChatGPT (captured Jan 2021 - Oct 2022) comments, reviews, forum answers, personal blog posts
and personal bios from WildAI-monthly, filtered to prose so that "messy web extraction" doesn't become a
proxy for "human". Documents already in the `wild_pre2023` test set are excluded.

Each human text gets one mirror. Generators and decoding settings rotate over the human rows (position
mod 6), so every generator covers every format and uses both decoding settings equally. Generators are
deliberately not Qwen: the zero-shot detectors use Qwen3.5 as their reference model, and scoring them on Qwen
output would flatter them. Half the texts add a repetition penalty (where zero-shot detectors break on RAID).

Generations are appended to data/gen/mirrors/<generator>.jsonl, so runs are resumable.
"""

from __future__ import annotations

import argparse
import json
import re
import time

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from authentic import DATA_DIR, RAW_DIR
from authentic.eval.testsets import SEED, n_words

OUT_DIR = DATA_DIR / "gen" / "mirrors"

FORMATS = {
    "Comment Section": "comment",
    "User Review": "customer review",
    "Q&A Forum": "forum answer",
    "Personal Blog": "personal blog post",
    "About (Pers.)": "personal 'About me' bio",
}

GENERATORS = {
    "gemma4-26b": "mlx-community/gemma-4-26b-a4b-it-4bit",
    "gpt-oss-20b": "mlx-community/gpt-oss-20b-MXFP4-Q8",
    "ministral3-14b": "mlx-community/Ministral-3-14B-Instruct-2512-4bit",
}

DECODING = {
    "sampling": {"temp": 0.8, "top_p": 0.95, "repetition_penalty": None},
    "sampling+penalty": {"temp": 0.8, "top_p": 0.95, "repetition_penalty": 1.15},
}

PROMPT = """Here is a {kind} someone posted online:

<text>
{text}
</text>

Write a different {kind} on the same topic, the way a real person would post it. Match its tone, register \
and length (about {n} words). Use your own wording and details; don't copy its sentences. Output only the \
{kind} itself, with no title, preamble or quotation marks."""

_URL = re.compile(r"https?://|www\.")


def is_prose(text: str) -> bool:
    """Reject extraction debris: mail headers, quoted replies, link lists, tables, menus."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return False
    if any(ln.lstrip().startswith(">") for ln in lines):
        return False
    if re.search(r"^(From|Date|Subject|To):", text, re.MULTILINE):
        return False
    if len(_URL.findall(text)) > 1:
        return False
    alpha = sum(c.isalpha() for c in text) / max(len(text), 1)
    words = n_words(text)
    short_lines = sum(len(ln.split()) < 4 for ln in lines) / len(lines)
    return alpha > 0.75 and short_lines < 0.3 and len(lines) <= max(3, words / 15)


def select_humans(
    n_per_format: int = 120, min_words: int = 60, max_words: int = 250
) -> pd.DataFrame:
    cols = ["id", "text", "month", "format", "topic", "pangram_label"]
    df = (
        ds.dataset(RAW_DIR / "wildai_monthly" / "monthly_sample", format="parquet")
        .to_table(columns=cols)
        .to_pandas()
    )
    df = df[(df.month >= "2021-01") & (df.month <= "2022-10") & df.format.isin(FORMATS)]
    df["doc_id"] = "wild:" + df["id"].astype(str)
    used = pd.read_parquet(
        DATA_DIR / "eval" / "wild_pre2023.parquet", columns=["doc_id"]
    )
    df = df[~df.doc_id.isin(set(used.doc_id))]
    df["n_words"] = df.text.map(n_words)
    df = df[df.n_words.between(min_words, max_words) & df.text.map(is_prose)]
    key = df.text.str.lower().str.replace(r"\s+", " ", regex=True).str[:300]
    df = df[~key.duplicated()]
    out = pd.concat(
        [
            g.sample(min(n_per_format, len(g)), random_state=SEED)
            for _, g in df.groupby("format")
        ],
        ignore_index=True,
    )
    return out[
        ["doc_id", "text", "format", "topic", "n_words", "month", "pangram_label"]
    ]


def _final_text(raw: str) -> str:
    """Strip reasoning channels (gpt-oss harmony format) and common wrappers from a generation."""
    raw = re.sub(
        r"<\|channel>thought.*?<channel\|>", "", raw, flags=re.DOTALL
    )  # Gemma 4 thinking
    if "<|channel|>final<|message|>" in raw:
        raw = raw.split("<|channel|>final<|message|>", 1)[1]
    raw = re.split(r"<\|(?:end|return|im_end)\|>|<end_of_turn>|<turn\|>|</s>", raw)[0]
    raw = raw.strip()
    if len(raw) > 1 and raw[0] == raw[-1] and raw[0] in "\"'":
        raw = raw[1:-1].strip()
    return raw


def generate(generator: str, limit: int | None = None) -> None:
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_logits_processors, make_sampler

    humans = pd.read_parquet(OUT_DIR / "humans.parquet")
    pos = np.arange(len(humans))
    names, decodings = list(GENERATORS), list(DECODING)
    humans = humans.assign(
        generator=[names[p % len(names)] for p in pos],
        decoding=[decodings[(p // len(names)) % len(decodings)] for p in pos],
    )
    humans = humans[humans.generator == generator]
    if limit:
        humans = humans.head(limit)
    path = OUT_DIR / f"{generator}.jsonl"
    done = set()
    if path.exists():
        done = {
            json.loads(ln)["human_doc_id"] for ln in path.read_text().splitlines() if ln
        }
    todo = humans[~humans.doc_id.isin(done)]
    if todo.empty:
        print(f"[{generator}] cached ({len(done)} rows)")
        return
    # Mistral tokenizers on the Hub ship a pre-tokenizer regex that transformers flags as wrong.
    tok_cfg = {"fix_mistral_regex": True} if generator.startswith("ministral") else {}
    model, tok = load(GENERATORS[generator], tokenizer_config=tok_cfg)
    # Bound MLX's buffer cache: without this, freed KV-cache buffers accumulate across generations until
    # the machine swaps and throughput collapses (~13 s -> ~5 min per text).
    mx.set_cache_limit(2 * 1024**3)
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    with path.open("a") as f:
        for i, (_, h) in enumerate(todo.iterrows()):
            dec = h.decoding
            cfg = DECODING[dec]
            msgs = [
                {
                    "role": "user",
                    "content": PROMPT.format(
                        kind=FORMATS[h.format], text=h.text, n=h.n_words
                    ),
                }
            ]
            # Keep reasoning short (gpt-oss) or off (Gemma 4: mlx_lm's chat template enables thinking by
            # default, which spends the token budget on planning notes instead of the post).
            kw = (
                {"reasoning_effort": "low"}
                if generator.startswith("gpt-oss")
                else {"enable_thinking": False}
                if generator.startswith("gemma")
                else {}
            )
            prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, **kw)
            raw = "".join(
                r.text
                for r in stream_generate(
                    model,
                    tok,
                    prompt,
                    max_tokens=int(h.n_words * 2.5)
                    + (600 if "reasoning_effort" in kw else 100),
                    sampler=make_sampler(temp=cfg["temp"], top_p=cfg["top_p"]),
                    logits_processors=make_logits_processors(
                        repetition_penalty=cfg["repetition_penalty"]
                    ),
                )
            )
            mx.clear_cache()
            text = _final_text(raw)
            rec = {
                "human_doc_id": h.doc_id,
                "generator": generator,
                "model": GENERATORS[generator],
                "decoding": dec,
                "text": text,
                "raw": raw,
                "seed": int(rng.integers(1 << 31)),
            }
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if (i + 1) % 20 == 0:
                rate = (i + 1) / (time.time() - t0)
                print(f"[{generator}] {i + 1}/{len(todo)} ({rate:.2f}/s)", flush=True)


def strip_markdown(text: str) -> str:
    """Remove markdown emphasis, blockquote and heading markers.

    The human side comes from web extraction, which has already dropped formatting, so leaving `**bold**` or
    `# headings` in generations would hand detectors a formatting tell unrelated to authorship.
    """
    text = re.sub(r"(\*\*|__)(.+?)\1", r"\2", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)([^*\n]+?)\*(?!\w)", r"\1", text)
    text = re.sub(r"^[ \t]{0,3}>[ \t]?", "", text, flags=re.MULTILINE)  # blockquotes
    return re.sub(r"^[ \t]{0,3}#{1,6}[ \t]+", "", text, flags=re.MULTILINE)


def load_generations() -> pd.DataFrame:
    rows = []
    for g in GENERATORS:
        p = OUT_DIR / f"{g}.jsonl"
        if p.exists():
            rows += [json.loads(ln) for ln in p.read_text().splitlines() if ln]
    df = pd.DataFrame(rows)
    if not df.empty:
        df["text"] = df["text"].map(strip_markdown)
    return df


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--n-per-format", type=int, default=120)
    g = sub.add_parser("generate")
    g.add_argument("--model", choices=list(GENERATORS), required=True)
    g.add_argument("--limit", type=int, default=None)
    args = p.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.cmd == "select":
        h = select_humans(args.n_per_format)
        h.to_parquet(OUT_DIR / "humans.parquet", index=False)
        print(h.groupby("format").size().to_string(), f"\n{len(h)} human texts")
    else:
        generate(args.model, args.limit)


if __name__ == "__main__":
    main()
