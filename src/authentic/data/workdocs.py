"""Work-related human documents and frontier-model counterparts, for the `work_docs` test set.

    uv run python -m authentic.data.workdocs select                  # humans -> data/gen/workdocs/humans.parquet
    uv run python -m authentic.data.workdocs briefs                  # local model writes a brief per human doc
    uv run python -m authentic.data.workdocs generate --model claude-sonnet-5-5 [--limit N] [--workers 4]

Human side: pre-ChatGPT (captured Jan 2021 - Oct 2022) organizational and professional writing from
WildAI-monthly: company announcements, "About us" pages, professional blog posts, explainer articles and
documentation. Documents already used by other test sets are excluded.

AI side: generated the way people actually use assistants, not by showing the model the human text and asking
for a copy. A local model (Gemma 4 26B, free) first turns each human document into a brief: topic, audience,
key points, tone, and terse notes. Each frontier generator then writes one document per human document, using
one of three workflows (rotated so every generator covers every workflow):

- `brief`   "Write a <kind> for <audience> about <topic>, covering <points>, in <tone>, about <n> words."
- `notes`   "Turn these notes into a <kind>": the expand-my-bullets workflow.
- `polish`  the human text itself, rewritten to sound more professional / engaging / persuasive. This is
            AI-*assisted* text: a human wrote the content and the model rewrote it.

Claude generations go through the Claude Code CLI (`claude -p`), so they count against a Claude subscription
instead of API credit. The CLI runs from an empty temporary directory with its system prompt replaced, no
tools, no MCP servers, no settings, skills or memory, so the model sees only a plain assistant system prompt
and the user's request.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from authentic import DATA_DIR, RAW_DIR
from authentic.data import gates, styles
from authentic.data.backends import (
    BACKENDS,
    QUOTAS,
    GenerationError,
    Ledger,
    QuotaExhausted,
)
from authentic.data.gates import EMAIL, PLACEHOLDER
from authentic.data.splits import (
    OVERLAP_MIN,
    TEST_ONLY_FAMILIES,
    VAL_SHARE,
    test_overlap,
)
from authentic.eval.testsets import SEED, n_words

OUT_DIR = DATA_DIR / "gen" / "workdocs"

KINDS = {
    "News (Org.)": "company announcement",
    "About (Org.)": "'About us' page for an organization",
    "Personal Blog": "professional blog post",
    "Knowledge Article": "explainer article",
    "Documentation": "documentation page",
}
# Blogs and explainers span every topic; keep the ones about work.
WORK_TOPICS = {
    "Finance & Business",
    "Education & Jobs",
    "Software",
    "Software Dev.",
    "Science & Tech.",
    "Industrial",
    "Hardware",
}
TOPIC_FILTERED = {"Personal Blog", "Knowledge Article"}

WORKFLOWS = (
    "brief",
    "brief",
    "notes",
    "polish",
)  # brief twice: it's the most common way people prompt
POLISH_GOALS = (
    "more professional",
    "clearer and more engaging",
    "tighter and more persuasive",
)

# Each generator: backend (see authentic.data.backends), model id, family, and which pools it writes for.
# Test-pool documents use `backend`; training-pool documents use `train_backend` when given, and add `train_opts`
# to `opts`. Claude goes through the subscription CLI for both pools. OpenAI models are test-only: the family
# is held out of training (authentic.data.splits). Append new generators at the end: a generator's position
# offsets its workflow rotation in the test pool.
GENERATORS = {
    "claude-opus-5-5": {"backend": "claude_cli", "model": "claude-opus-5-5", "family": "claude", "pools": ("test",)},
    "claude-sonnet-5-5": {
        "backend": "claude_cli", "model": "claude-sonnet-5-5", "family": "claude", "pools": ("test", "train"),
    },
    "gpt-5.5": {
        # Paid, on Flex (Batch rates, $2.50 / $15 per M tokens): about 1 cent a document.
        "backend": "openai", "model": "gpt-5.5-2026-04-23", "family": "openai", "pools": ("test",),
        "quota": "openai-paid", "opts": {"reasoning_effort": "low", "service_tier": "flex"},
    },
    "gemini-3.6-flash": {
        # Requests for 3.5 Flash were served by 3.6 Flash, so we ask for 3.6 by name (3.8 was overloaded on Nov 18,
        # 2026). Confirm ids with `models gemini`.
        "backend": "gemini", "model": "gemini-3.6-flash", "family": "gemini", "pools": ("test", "train"),
        "quota": "gemini-free",
        # Training documents think less: reasoning tokens were 3x the output tokens at the default level.
        "train_opts": {"thinking_level": "low"},
    },
    "claude-haiku-5-5": {"backend": "claude_cli", "model": "claude-haiku-5-5", "family": "claude", "pools": ("train",)},
    "gemma4-26b": {
        "backend": "mlx", "model": "mlx-community/gemma-4-26b-a4b-it-4bit", "family": "gemma", "pools": ("train",),
    },
    "ministral3-14b": {
        "backend": "mlx", "model": "mlx-community/Ministral-3-14B-Instruct-2512-4bit", "family": "mistral",
        "pools": ("train",),
    },
    # OpenAI's current generation (Nov 2026). Both 6.1 Sol and 5.5 draw on the data-sharing allowance's larger group.
    "gpt-6.1-sol": {
        "backend": "openai", "model": "gpt-6.1-sol", "family": "openai", "pools": ("test",),
        "quota": "openai-free", "opts": {"reasoning_effort": "low"},
    },
}  # fmt: skip
TEST_GENERATORS = [g for g, c in GENERATORS.items() if "test" in c["pools"]]
TRAIN_GENERATORS = [g for g, c in GENERATORS.items() if "train" in c["pools"]]
assert not {GENERATORS[g]["family"] for g in TRAIN_GENERATORS} & TEST_ONLY_FAMILIES

POOLS = {"test": OUT_DIR, "train": DATA_DIR / "gen" / "worktrain"}

_URL = re.compile(r"https?://|www\.")


def is_doc_prose(text: str) -> bool:
    """Reject extraction debris but allow the headings and bullet lists real documents have."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines or any(ln.lstrip().startswith(">") for ln in lines):
        return False
    if len(_URL.findall(text)) > 2:
        return False
    alpha = sum(c.isalpha() for c in text) / max(len(text), 1)
    short_lines = sum(len(ln.split()) < 4 for ln in lines) / len(lines)
    return alpha > 0.72 and short_lines < 0.5


def select_humans(
    n_per_kind: int = 60, min_words: int = 150, max_words: int = 900
) -> pd.DataFrame:
    cols = ["id", "text", "month", "format", "topic", "url", "pangram_label"]
    df = (
        ds.dataset(RAW_DIR / "wildai_monthly" / "monthly_sample", format="parquet")
        .to_table(columns=cols)
        .to_pandas()
    )
    df = df[(df.month >= "2021-01") & (df.month <= "2022-10") & df.format.isin(KINDS)]
    df = df[~df.format.isin(TOPIC_FILTERED) | df.topic.isin(WORK_TOPICS)]
    df["doc_id"] = "wild:" + df["id"].astype(str)
    used = set(
        pd.read_parquet(
            DATA_DIR / "eval" / "wild_pre2023.parquet", columns=["doc_id"]
        ).doc_id
    )
    mirrors = DATA_DIR / "gen" / "mirrors" / "humans.parquet"
    if mirrors.exists():
        used |= set(pd.read_parquet(mirrors, columns=["doc_id"]).doc_id)
    df = df[~df.doc_id.isin(used)]
    df["n_words"] = df.text.map(n_words)
    df = df[df.n_words.between(min_words, max_words) & df.text.map(is_doc_prose)]
    df = df[~df.text.str[:400].str.contains("cookie", case=False)]
    key = df.text.str.lower().str.replace(r"\s+", " ", regex=True).str[:300]
    df = df[~key.duplicated()]
    out = pd.concat(
        [
            g.sample(min(n_per_kind, len(g)), random_state=SEED)
            for _, g in df.groupby("format")
        ],
        ignore_index=True,
    )
    out["kind"] = out.format.map(KINDS)
    return out[
        [
            "doc_id",
            "text",
            "format",
            "kind",
            "topic",
            "url",
            "n_words",
            "month",
            "pangram_label",
        ]
    ]


DESIGN_KIND = "design proposal for a software project"
EMAIL_KIND = "work email"
DESIGN_SOURCES = ("RFC (Rust)", "PEP (Python)", "KEP (Kubernetes)")
_FORWARDED = re.compile(
    r"forwarded|original message|unsubscribe|click here", re.IGNORECASE
)


def select_extra(
    n_per_kind: int = 60,
    min_words: int = 150,
    max_words: int = 900,
    exclude: set[str] = frozenset(),
) -> pd.DataFrame:
    """Design proposals (RFCs, PEPs, KEPs; equal shares) and Enron work emails, from authentic.data.worksrc."""
    from authentic.data.worksrc import SRC

    df = pd.read_parquet(SRC / "extracted.parquet")
    df = df[df.n_words.between(min_words, max_words) & ~df.doc_id.isin(exclude)]
    df = df[df.text.map(is_doc_prose)]
    per_source = n_per_kind // len(DESIGN_SOURCES)
    design = pd.concat(
        [
            df[df.source == s].sample(per_source, random_state=SEED)
            for s in DESIGN_SOURCES
        ]
    ).assign(kind=DESIGN_KIND, topic="Software Dev.")
    email = df[(df.source == "Enron email") & ~df.text.str.contains(_FORWARDED)]
    email = email[email.n_words <= 700].sample(n_per_kind, random_state=SEED)
    email = email.assign(kind=EMAIL_KIND, topic="Finance & Business")
    out = pd.concat([design, email], ignore_index=True)
    return out.assign(format=out.source, url="", month=out.date, pangram_label="n/a")[
        [
            "doc_id",
            "text",
            "format",
            "kind",
            "topic",
            "url",
            "n_words",
            "month",
            "pangram_label",
        ]
    ]


LINKEDIN_KIND = "LinkedIn post"
LINKEDIN_CSV = RAW_DIR / "linkedin" / "influencers_data.csv"
LINKEDIN_SCRAPED = pd.Period(
    "2021-02", freq="M"
)  # newest posts cite Feb 2021; none mention ChatGPT
_SEE_MORE = re.compile(r"\s*…\s*see more\s*$")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:!?)])")


def clean_post(text: str) -> str:
    """Undo scrape artifacts: the "…see more" button text and the runs of spaces left around @mentions and
    hashtags. Applied to both sides of the `linkedin` set, so spacing can't act as a label."""
    text = _SEE_MORE.sub("", text)
    text = re.sub(r"[ \t]*\n[ \t\n]*", "\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return _SPACE_BEFORE_PUNCT.sub(r"\1", text).strip()


def _months_before(rel: str) -> int:
    m = re.match(r"(\d+) (day|week|month|year)s? ago", str(rel))
    if not m:
        return 0
    n, unit = int(m.group(1)), m.group(2)
    return {"day": 0, "week": 0, "month": n, "year": 12 * n}[unit]


# Author split (authentic.data.splits, rule 6): of the authors with at least LINKEDIN_PER_TEST_AUTHOR test-length
# posts, LINKEDIN_TEST_AUTHORS chosen by hash are test-only; every other author's posts can train, 10% of those
# authors for validation.
LINKEDIN_TEST_AUTHORS = 25
LINKEDIN_PER_TEST_AUTHOR = 12
LINKEDIN_TEST_MIN_WORDS = 75
LINKEDIN_TRAIN_MIN_WORDS = 50
LINKEDIN_PER_TRAIN_AUTHOR = 150  # a few authors wrote most of the posts
LINKEDIN_MAX_CHARS = 1250  # the scrape cuts posts at ~1,300 characters, mid-word


def _author_hash(name: str) -> str:
    return hashlib.sha1(f"linkedin-author|{name}".encode()).hexdigest()


@lru_cache
def linkedin_posts() -> pd.DataFrame:
    """Every usable Kaggle post: cleaned, deduplicated, under the scrape's length cut, with its author's split."""
    df = pd.read_csv(
        LINKEDIN_CSV,
        low_memory=False,
        usecols=["name", "content", "time_spent", "media_type"],
    )
    df = df[df.content.notna()].reset_index().rename(columns={"index": "row"})
    df["text"] = df.content.map(clean_post)
    df = df[~df.text.str.lower().duplicated()]
    df["n_words"] = df.text.map(n_words)
    df = df[
        (df.n_words >= LINKEDIN_TRAIN_MIN_WORDS)
        & (df.text.str.len() <= LINKEDIN_MAX_CHARS)
    ]
    df["doc_id"] = "linkedin:" + df.row.astype(str)
    long = df[df.n_words >= LINKEDIN_TEST_MIN_WORDS].groupby("name").size()
    eligible = sorted(long[long >= LINKEDIN_PER_TEST_AUTHOR].index, key=_author_hash)
    test = set(eligible[:LINKEDIN_TEST_AUTHORS])
    df["split"] = [
        "test"
        if a in test
        else "val"
        if int(_author_hash(a)[-8:], 16) / 16**8 < VAL_SHARE
        else "train"
        for a in df.name
    ]
    return df


def _linkedin_rows(df: pd.DataFrame) -> pd.DataFrame:
    month = [str(LINKEDIN_SCRAPED - _months_before(r)) for r in df.time_spent]
    return pd.DataFrame(
        {
            "doc_id": df.doc_id,
            "text": df.text,
            "format": "LinkedIn " + df.media_type.fillna("post"),
            "kind": LINKEDIN_KIND,
            "topic": "LinkedIn",
            "url": "",
            "n_words": df.n_words,
            "month": month,
            "pangram_label": "n/a",
        }
    ).reset_index(drop=True)


def linkedin_test_ids() -> set[str]:
    p = linkedin_posts()
    return set(p.doc_id[p.split == "test"])


def select_linkedin(existing: set[str] = frozenset()) -> pd.DataFrame:
    """Test pool: top up each test author to LINKEDIN_PER_TEST_AUTHOR posts of 75+ words. Posts already in the pool
    count toward the quota (rows are append-only; rows from authors who moved to training stay in the table and
    are filtered out when the test set is built)."""
    p = linkedin_posts()
    p = p[(p.split == "test") & (p.n_words >= LINKEDIN_TEST_MIN_WORDS)]
    have = p[p.doc_id.isin(existing)].groupby("name").size()
    p = p[~p.doc_id.isin(existing)].sample(frac=1, random_state=SEED)
    quota = LINKEDIN_PER_TEST_AUTHOR - p.name.map(have).fillna(0)
    return _linkedin_rows(p[p.groupby("name").cumcount() < quota])


def select_linkedin_train(existing: set[str] = frozenset()) -> pd.DataFrame:
    """Training pool: posts of 50+ words by non-test authors, at most LINKEDIN_PER_TRAIN_AUTHOR each."""
    p = linkedin_posts()
    p = p[(p.split != "test") & ~p.doc_id.isin(existing)].sample(
        frac=1, random_state=SEED
    )
    p = p[p.groupby("name").cumcount() < LINKEDIN_PER_TRAIN_AUTHOR]
    return _linkedin_rows(p).assign(
        group="linkedin-author:" + p.name.map(_author_hash).str[:12].values,
        split=p.split.values,
    )


# Training-only kinds: more of the commercial writing people do at work.
TRAIN_KINDS = {
    **KINDS,
    "Product Page": "product page",
    "Tutorial": "how-to guide",
    "Customer Support": "customer support article",
}
TRAIN_TOPIC_FILTERED = TOPIC_FILTERED | {"Tutorial"}
# Caps so no one kind dominates: Enron has ~18k usable emails, WildAI ~15k product pages.
MAX_PER_KIND = {"work email": 5000, "product page": 3000}
_COLS = [
    "doc_id",
    "text",
    "format",
    "kind",
    "topic",
    "url",
    "n_words",
    "month",
    "pangram_label",
]


def select_train(
    min_words: int = 100, max_words: int = 900, caps: dict[str, int] | None = None
) -> pd.DataFrame:
    """The training pool: every usable pre-ChatGPT work document not held out for testing (authentic.data.splits).

    Same sources and filters as the test pool, plus product pages, how-to guides and support articles, with a
    lower minimum length. Rows are shuffled once, deterministically; the pool is append-only after that.
    `caps={}` lifts the per-kind caps (hard-negative mining reads what they left out).
    """
    from authentic.data.splits import assign
    from authentic.data.worksrc import SRC

    cols = ["id", "text", "month", "format", "topic", "url", "pangram_label"]
    web = ds.dataset(
        RAW_DIR / "wildai_monthly" / "monthly_sample", format="parquet"
    ).to_table(columns=cols)
    web = web.to_pandas()
    web = web[
        (web.month >= "2021-01")
        & (web.month <= "2022-10")
        & web.format.isin(TRAIN_KINDS)
    ]
    web = web[~web.format.isin(TRAIN_TOPIC_FILTERED) | web.topic.isin(WORK_TOPICS)]
    web = web.assign(
        doc_id="wild:" + web["id"].astype(str), kind=web.format.map(TRAIN_KINDS)
    )
    web = web[~web.text.str[:400].str.contains("cookie", case=False)]

    src = pd.read_parquet(SRC / "extracted.parquet")
    design = src[src.source.isin(DESIGN_SOURCES)].assign(
        kind=DESIGN_KIND, topic="Software Dev."
    )
    email = src[(src.source == "Enron email") & ~src.text.str.contains(_FORWARDED)]
    email = email[email.n_words <= 700].assign(
        kind=EMAIL_KIND, topic="Finance & Business"
    )
    other = pd.concat([design, email], ignore_index=True)
    other = other.assign(
        format=other.source, url="", month=other.date, pangram_label="n/a"
    )

    df = pd.concat([web, other], ignore_index=True)
    df["n_words"] = df.text.map(n_words)
    df = df[df.n_words.between(min_words, max_words) & df.text.map(is_doc_prose)]
    key = df.text.str.lower().str.replace(r"\s+", " ", regex=True).str[:300]
    df = df[~key.duplicated()]
    df = df.sample(frac=1.0, random_state=SEED)
    rank = df.groupby("kind").cumcount()
    caps = MAX_PER_KIND if caps is None else caps
    df = df[rank < df.kind.map(caps).fillna(len(df))]
    df = assign(df[_COLS].reset_index(drop=True))
    return df.reset_index(drop=True)


_SIGNOFF = re.compile(
    r"\n\s*(best|thanks|thank you|many thanks|regards|best regards|kind regards|warm regards|cheers|"
    r"sincerely)\b[^\n]{0,20}\s*(\n[^\n]{0,40}){0,3}\s*$",
    re.IGNORECASE,
)


def email_body(text: str) -> str:
    """Match AESLC's email format: no subject line, no sign-off or signature, whitespace collapsed.

    AESLC bodies were cleaned of headers and signatures and split one sentence per line, so their layout is
    an artifact. Both sides of `work email` are flattened to a single paragraph, and AI emails lose the
    subject and sign-off the human side never has.
    """
    text = re.sub(r"^\s*subject:[^\n]*\n+", "", text.strip(), flags=re.IGNORECASE)
    return " ".join(_SIGNOFF.sub("", text).split())


# ---------------------------------------------------------------------------------------------- briefs

BRIEF_MODEL = "mlx-community/gemma-4-26b-a4b-it-4bit"

BRIEF_PROMPT = """Below is a {kind}. Describe the writing task behind it, so that someone else could write a \
new document with the same purpose without seeing this one.

<document>
{text}
</document>

Keep the specific details a writer would need: the names of the organization, its products and places,
dates, figures and other facts. Paraphrase; don't copy sentences from the document.

Answer with JSON only, using these keys:
- "audience": who it is written for (a few words)
- "topic": one sentence saying what the document should do, starting with a verb ("Introduce ...", \
"Announce ...", "Explain ...") and naming the organization or product
- "key_points": a list of 3 to 6 short points it makes, with their specific names and figures
- "tone": a few words describing its tone
- "notes": the same content as rough notes the author might jot down before writing: terse fragments and \
abbreviations, one per line, no full sentences"""


def _parse_json(raw: str) -> dict | None:
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    keys = {"audience", "topic", "key_points", "tone", "notes"}
    if not keys <= set(d):
        return None
    if isinstance(d["notes"], list):
        d["notes"] = "\n".join(map(str, d["notes"]))
    if isinstance(d["key_points"], str):
        d["key_points"] = [
            p.strip("-• ") for p in d["key_points"].splitlines() if p.strip()
        ]
    return d


def write_briefs(
    pool: str = "test", limit: int | None = None, generators: list[str] | None = None
) -> None:
    """Write a brief per human document (resumable). In the training pool, `generators` restricts this to the
    documents assigned to those generators, so a generator can start before the whole pool has briefs."""
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    from authentic.data.mirrors import _final_text

    out = POOLS[pool]
    humans = pd.read_parquet(out / "humans.parquet")
    if pool == "train":
        humans = train_assignments(humans)
        humans = humans[
            humans.workflow != "polish"
        ]  # polishing works from the human text, not a brief
        if generators:
            humans = humans[humans.generator.isin(generators)]
    path = out / "briefs.jsonl"
    done = set()
    if path.exists():
        done = {
            json.loads(ln)["human_doc_id"] for ln in path.read_text().splitlines() if ln
        }
    todo = humans[~humans.doc_id.isin(done)]
    if (
        pool == "train"
    ):  # target-domain rows first, so budget-capped generators reach them
        todo = todo.sort_values("kind", key=lambda k: k != LINKEDIN_KIND, kind="stable")
    if limit:
        todo = todo.head(limit)
    if todo.empty:
        print(f"briefs cached ({len(done)} rows)")
        return
    model, tok = load(BRIEF_MODEL)
    mx.set_cache_limit(2 * 1024**3)
    t0 = time.time()
    with path.open("a") as f:
        for i, (_, h) in enumerate(todo.iterrows()):
            msgs = [
                {
                    "role": "user",
                    "content": BRIEF_PROMPT.format(kind=h.kind, text=h.text),
                }
            ]
            prompt = tok.apply_chat_template(
                msgs, add_generation_prompt=True, enable_thinking=False
            )
            brief = None
            for _attempt in range(3):
                raw = generate(
                    model, tok, prompt, max_tokens=700, sampler=make_sampler(temp=0.3)
                )
                mx.clear_cache()
                brief = _parse_json(_final_text(raw))
                if brief:
                    break
            if brief is None:
                print(f"no brief for {h.doc_id}", flush=True)
                continue
            f.write(json.dumps({"human_doc_id": h.doc_id, **brief}) + "\n")
            f.flush()
            if (i + 1) % 20 == 0:
                print(
                    f"briefs {i + 1}/{len(todo)} ({(i + 1) / (time.time() - t0):.2f}/s)",
                    flush=True,
                )


def load_briefs(pool: str = "test") -> pd.DataFrame:
    path = POOLS[pool] / "briefs.jsonl"
    if not path.exists():
        return pd.DataFrame(columns=["human_doc_id"])
    return pd.DataFrame([json.loads(ln) for ln in path.read_text().splitlines() if ln])


# ------------------------------------------------------------------------------------------ generation


def _round_words(n: int) -> int:
    """People ask for "about 300 words", not "about 287 words"."""
    return int(max(50, round(n / 50) * 50))


def build_prompt(workflow: str, h, brief: dict | None, rng: np.random.Generator) -> str:
    n = _round_words(h.n_words)
    if workflow != "polish":
        brief = {**brief, "audience": brief["audience"].strip().rstrip(".")}
    if workflow == "brief":
        points = "\n".join(f"- {p}" for p in brief["key_points"])
        return (
            f"Write a {h.kind} for {brief['audience']}. Goal: {brief['topic']}\n\n"
            f"Points to cover:\n{points}\n\nTone: {brief['tone']}. Around {n} words. "
            "Output only the text itself."
        )
    if workflow == "notes":
        return (
            f"Turn my notes into a {h.kind} for {brief['audience']}, around {n} words. "
            f"Output only the finished text.\n\n{brief['notes']}"
        )
    if workflow == "polish":
        goal = POLISH_GOALS[rng.integers(len(POLISH_GOALS))]
        return (
            f"Polish this {h.kind} so it reads {goal}. Keep the facts and roughly the same length. "
            f"Output only the revised text.\n\n{h.text}"
        )
    raise ValueError(workflow)


def train_prompt(h, brief: dict | None, rng: np.random.Generator) -> tuple[str, dict]:
    """Training-pool prompt: an edit type for `polish` documents (phrasing from the document's split) and a
    style for every document (see authentic.data.styles). Returns the prompt and what was chosen."""
    style, style_text = styles.pick_style(h.doc_id)
    meta = {"style": style}
    if h.workflow == "polish":
        edit = styles.pick_edit(h.doc_id, h.split)
        prompt = styles.edit_prompt(edit, h.kind, h.text, h.doc_id)
        meta |= {"edit_type": edit["type"], "edit_prompt": edit["id"]}
    else:
        prompt = build_prompt(h.workflow, h, brief, rng)
    return styles.with_style(prompt, style_text), meta


def assignments(humans: pd.DataFrame, generator: str) -> pd.DataFrame:
    """Test pool: every generator writes for every human; workflow rotated by position, offset per generator."""
    offset = list(GENERATORS).index(generator)
    pos = np.arange(len(humans))
    return humans.assign(
        workflow=[WORKFLOWS[(p + offset) % len(WORKFLOWS)] for p in pos]
    )


def train_assignments(humans: pd.DataFrame) -> pd.DataFrame:
    """Training pool: each human document gets one generator and one workflow, rotated by position.

    Humans are all negatives; how many of each generator's assignments actually get generated depends on its
    budget (`generate --limit`), so every generator sees a spread of kinds and workflows.
    """
    pos = np.arange(len(humans))
    n = len(TRAIN_GENERATORS)
    return humans.assign(
        generator=[TRAIN_GENERATORS[p % n] for p in pos],
        workflow=[WORKFLOWS[(p // n) % len(WORKFLOWS)] for p in pos],
    )


def max_output_tokens(n_words: int, cfg: dict) -> int:
    """Room for the document (~1.5 tokens/word, plus slack for overshoot) and any reasoning."""
    reasoning = {"openai": 2000, "gemini": 3000}.get(cfg["backend"], 0)
    return int(n_words * 2.5) + 200 + reasoning


def generate(
    generator: str,
    pool: str = "test",
    limit: int | None = None,
    workers: int = 4,
    model_id: str | None = None,
    quota_overrides: dict | None = None,
) -> None:
    from authentic.data.mirrors import _final_text

    cfg = dict(GENERATORS[generator])
    if pool == "train" and "train_opts" in cfg:
        cfg["opts"] = {**cfg.get("opts", {}), **cfg["train_opts"]}
    if pool not in cfg["pools"]:
        raise SystemExit(f"{generator} does not write for the {pool} pool")
    model = model_id or cfg["model"]
    backend_name = (
        cfg.get("train_backend", cfg["backend"]) if pool == "train" else cfg["backend"]
    )
    backend = BACKENDS[backend_name]
    quota = QUOTAS.get(cfg.get("quota", ""))
    if quota and quota_overrides:
        quota = type(quota)(
            **{
                **quota.__dict__,
                **{k: v for k, v in quota_overrides.items() if v is not None},
            }
        )
    opts = dict(cfg.get("opts", {}))
    if (
        backend_name == "mlx"
    ):  # each worker is a slot in one batched local model (backends._MLXEngine)
        opts["slots"] = workers
    elif quota:
        workers = 1  # quota pacing is serial
    ledger = Ledger()

    out = POOLS[pool]
    humans = pd.read_parquet(out / "humans.parquet")
    briefs = {b["human_doc_id"]: b for b in load_briefs(pool).to_dict("records")}
    # Positions come from the full human table (rows are only ever appended), so a document's workflow
    # doesn't change as more briefs are written or more sources are added.
    if pool == "train":
        humans = train_assignments(humans)
        humans = humans[
            humans.generator == generator
        ]  # train and val rows both get AI counterparts
        humans = humans[test_overlap(humans.text) < OVERLAP_MIN]
    else:
        humans = assignments(humans, generator)
    humans = humans[humans.doc_id.isin(briefs) | (humans.workflow == "polish")]
    path = out / f"{generator}.jsonl"
    done = set()
    if path.exists():
        done = {
            json.loads(ln)["human_doc_id"] for ln in path.read_text().splitlines() if ln
        }
    todo = humans[~humans.doc_id.isin(done)]
    if (
        pool == "train"
    ):  # target-domain rows first, so budget-capped generators reach them
        todo = todo.sort_values("kind", key=lambda k: k != LINKEDIN_KIND, kind="stable")
    if limit:
        todo = todo.head(max(0, limit - len(done & set(humans.doc_id))))
    if todo.empty:
        print(f"[{generator}] cached ({len(done)} rows)")
        return
    rng = np.random.default_rng(SEED + len(done))
    if pool == "train":
        jobs = [
            (h, *train_prompt(h, briefs.get(h.doc_id), rng)) for h in todo.itertuples()
        ]
    else:
        jobs = [
            (h, build_prompt(h.workflow, h, briefs.get(h.doc_id), rng), {})
            for h in todo.itertuples()
        ]
    lock, t0, n_ok, n_err = threading.Lock(), time.time(), 0, 0
    print(
        f"[{generator}] {len(jobs)} to write ({pool} pool, {backend_name}, {model})",
        flush=True,
    )

    def call(h, prompt):
        mot = max_output_tokens(h.n_words, cfg)
        if quota:
            ledger.reserve(quota, est_tokens=len(prompt) // 3 + mot)
        res = backend(prompt, model, max_output_tokens=mot, **opts)
        if quota:
            ledger.record(quota, res["tokens"], model)
        return res

    def run(job):
        h, prompt, meta = job
        res = call(h, prompt)
        # One retry for unfilled "[Company Name]" slots, or for an email address the human text didn't have
        # (the CLI injects the account's email into context, and models sometimes sign emails with it).
        # The builder drops whatever still has either.
        blank = PLACEHOLDER.search(gates.clean(res["raw"])) and h.workflow != "polish"
        if blank or _new_email(res["raw"], h.text):
            res = call(h, prompt)
        return h, prompt, meta, res

    stop = False
    with path.open("a") as f, ThreadPoolExecutor(workers) as pool_ex:
        futures = [pool_ex.submit(run, j) for j in jobs]
        for fut in as_completed(futures):
            if stop:
                continue
            try:
                h, prompt, meta, res = fut.result()
            except QuotaExhausted as e:
                print(
                    f"[{generator}] quota reached, resume on a later day: {e}",
                    flush=True,
                )
                stop = True
            except GenerationError as e:
                n_err += 1
                print(f"[{generator}] error: {e}", flush=True)
                # On a free tier every failed attempt spends quota: stop early and let a later run retry.
                if quota and n_err >= 2 or n_err >= 5 and n_ok == 0 or n_err >= 20:
                    print(
                        f"[{generator}] too many errors (usage limit?); stopping",
                        flush=True,
                    )
                    stop = True
            else:
                new_email = _new_email(res["raw"], h.text)
                res["raw"] = scrub_emails(res["raw"], h.text)
                rec = {
                    "human_doc_id": h.doc_id,
                    "generator": generator,
                    "model": model,
                    "backend": backend_name,
                    "workflow": h.workflow,
                    "opts": cfg.get("opts") or None,
                    **meta,
                    "prompt": prompt,
                    "text": gates.clean(_final_text(res["raw"])),
                    "raw": res["raw"],
                    "usage": res["usage"],
                    "model_version": res.get("model_version"),
                    "placeholder": bool(PLACEHOLDER.search(gates.clean(res["raw"]))),
                    # The CLI injects account context (e.g. the account email). Addresses the human text didn't
                    # contain are scrubbed before anything is written, and the row is flagged so builders drop it.
                    "new_email": new_email,
                }
                with lock:
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                n_ok += 1
                if n_ok % 10 == 0:
                    print(
                        f"[{generator}] {n_ok}/{len(jobs)} ({n_ok / (time.time() - t0) * 60:.1f}/min)",
                        flush=True,
                    )
            if stop:
                for other in futures:
                    other.cancel()
    print(f"[{generator}] done: {n_ok} written, {n_err} errors")


def scrub_emails(generated: str, source: str) -> str:
    keep = set(EMAIL.findall(source))
    return EMAIL.sub(
        lambda m: m.group(0) if m.group(0) in keep else "<email removed>", generated
    )


def _new_email(generated: str, source: str) -> bool:
    return bool(set(EMAIL.findall(generated)) - set(EMAIL.findall(source)))


def load_generations(pool: str = "test") -> pd.DataFrame:
    """Every generation in a pool, with gate results: `drop` lists the reasons (authentic.data.gates, plus
    `duplicate` and, in the training pool, `test_overlap`), `keep` is true when there are none, and `change` is
    the share of words an edit changed."""
    from authentic.data.mirrors import strip_markdown

    rows = []
    for g in GENERATORS:
        p = POOLS[pool] / f"{g}.jsonl"
        if p.exists():
            lines = [ln for ln in p.read_text().splitlines() if ln]
            if lines and not lines[-1].endswith("}"):  # a generator is mid-write
                lines = lines[:-1]
            rows += [json.loads(ln) for ln in lines]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["text"] = df["text"].map(lambda t: strip_markdown(gates.clean(t)))
    humans = pd.read_parquet(POOLS[pool] / "humans.parquet", columns=["doc_id", "text"])
    human = df.human_doc_id.map(
        dict(zip(humans.doc_id, humans.text, strict=True))
    ).fillna("")
    # Addresses were scrubbed before writing, so the stored flag is what records a new email.
    drop = [
        list(dict.fromkeys(gates.reasons(t, h, w) + (["new_email"] if e else [])))
        for t, h, w, e in zip(
            df.text, human, df.workflow, df.new_email.fillna(False), strict=True
        )
    ]
    for i in np.flatnonzero(gates.near_duplicates(df.text.tolist())):
        drop[i] = [*drop[i], "duplicate"]
    if pool == "train":
        overlap = dict(
            zip(humans.doc_id, test_overlap(humans.text) >= OVERLAP_MIN, strict=True)
        )
        for i, d in enumerate(df.human_doc_id):
            if overlap.get(d):
                drop[i] = [*drop[i], "test_overlap"]
    df["drop"] = drop
    df["keep"] = [not d for d in drop]
    df["change"] = [
        gates.change(h, t) if w == "polish" else np.nan
        for t, h, w in zip(df.text, human, df.workflow, strict=True)
    ]
    return df


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--pool", choices=list(POOLS), default="test")
    s.add_argument("--n-per-kind", type=int, default=60)
    s.add_argument(
        "--extra",
        action="store_true",
        help="test pool: append design proposals and Enron emails (authentic.data.worksrc)",
    )
    s.add_argument(
        "--linkedin",
        action="store_true",
        help="append LinkedIn influencer posts (data/raw/linkedin, Kaggle): test authors to the test pool, the rest to the training pool",
    )
    b = sub.add_parser("briefs")
    b.add_argument("--pool", choices=list(POOLS), default="test")
    b.add_argument("--limit", type=int, default=None)
    b.add_argument(
        "--generators",
        nargs="*",
        help="train pool: only documents assigned to these generators",
    )
    g = sub.add_parser("generate")
    g.add_argument("--model", choices=list(GENERATORS), required=True)
    g.add_argument("--pool", choices=list(POOLS), default="test")
    g.add_argument(
        "--limit",
        type=int,
        default=None,
        help="total documents wanted from this generator in the pool",
    )
    g.add_argument("--workers", type=int, default=4)
    g.add_argument("--model-id", help="override the provider's model id (see `models`)")
    g.add_argument(
        "--daily-tokens", type=int, help="override the quota's daily token cap"
    )
    g.add_argument(
        "--daily-requests", type=int, help="override the quota's daily request cap"
    )
    g.add_argument("--rpm", type=int, help="override the quota's requests per minute")
    m = sub.add_parser("models", help="list the model ids an API key can use")
    m.add_argument("provider", choices=["openai", "gemini", "anthropic"])
    sub.add_parser("usage", help="today's usage against each quota")
    args = p.parse_args()
    if args.cmd == "models":
        from authentic.data.backends import list_models

        print("\n".join(list_models(args.provider)))
        return
    if args.cmd == "usage":
        for q in QUOTAS.values():
            tokens, requests = Ledger().used(q)
            print(
                f"{q.name} ({q.day()}): {tokens:,} tokens / {q.daily_tokens}, {requests} requests / {q.daily_requests}"
            )
        return
    out = POOLS[args.pool]
    out.mkdir(parents=True, exist_ok=True)
    if args.cmd == "select":
        path = out / "humans.parquet"
        if args.pool == "train" and args.linkedin:
            h = pd.read_parquet(path)
            new = select_linkedin_train(existing=set(h.doc_id))
            h = pd.concat(
                [h, new], ignore_index=True
            )  # append only: positions fix assignments
        elif args.pool == "train":
            if path.exists():
                raise SystemExit(
                    f"{path} exists; the training pool is append-only (delete it to rebuild)"
                )
            h = select_train()
        elif args.linkedin:
            h = pd.read_parquet(path)
            new = select_linkedin(existing=set(h.doc_id))
            h = pd.concat(
                [h, new], ignore_index=True
            )  # append only: positions fix workflows
        elif args.extra:
            h = pd.read_parquet(path)
            new = select_extra(args.n_per_kind, exclude=set(h.doc_id))
            h = pd.concat(
                [h, new], ignore_index=True
            )  # append only: positions fix workflows
        else:
            h = select_humans(args.n_per_kind)
        h.to_parquet(path, index=False)
        print(
            h.groupby("kind").n_words.describe()[["count", "50%"]].to_string(),
            f"\n{len(h)} human docs",
        )
    elif args.cmd == "briefs":
        write_briefs(args.pool, args.limit, args.generators)
    else:
        overrides = {
            "daily_tokens": args.daily_tokens,
            "daily_requests": args.daily_requests,
            "rpm": args.rpm,
        }
        generate(
            args.model, args.pool, args.limit, args.workers, args.model_id, overrides
        )


if __name__ == "__main__":
    main()
