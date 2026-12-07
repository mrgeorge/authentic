"""Build normalized test sets from raw sources into data/eval/<name>.parquet.

Every test set shares one schema:

    id            unique row id ("<doc_id>@<length_bucket>")
    doc_id        id of the underlying document
    text          text shown to detectors (possibly truncated)
    label         1 = AI, 0 = human (see each builder for what "AI" means there)
    testset       test set name
    domain        topic/genre slice
    generator     model that produced the text ("human" for human rows)
    attack        adversarial attack applied ("none" if not)
    length_bucket "full" or the word count the text was truncated to ("50", "100", ...)
    n_words       word count of `text`
    ref_pangram   Pangram's P(AI)-like fraction when the source provides it (else NaN)
    decoding      RAID AI rows: "greedy" | "sampling", plus "+penalty" with repetition penalty; else "n/a"
    boilerplate   text starts with cookie/consent/privacy banner text

Truncated variants keep the original whitespace (newlines matter for social-post formatting) and are
only produced for documents that have at least that many words.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Callable

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

from authentic import EVAL_DIR, RAW_DIR

SEED = 20261110
LENGTH_BUCKETS = (50, 100)  # in addition to "full"
_WORD = re.compile(r"\S+")


def truncate_words(text: str, n: int) -> str:
    """First n whitespace-delimited words of text, preserving original whitespace."""
    for i, m in enumerate(_WORD.finditer(text)):
        if i == n - 1:
            return text[: m.end()]
    return text


def n_words(text: str) -> int:
    return sum(1 for _ in _WORD.finditer(text))


def sample_per_group(
    df: pd.DataFrame, by: list[str], n: int, seed: int = SEED
) -> pd.DataFrame:
    """Up to n rows from each group, deterministically."""
    return pd.concat(
        [
            g.sample(min(n, len(g)), random_state=seed)
            for _, g in df.groupby(by, sort=True)
        ],
        ignore_index=True,
    )


def with_length_buckets(
    docs: pd.DataFrame, buckets=LENGTH_BUCKETS, only: pd.Series | None = None
) -> pd.DataFrame:
    """Expand documents into rows per length bucket. `only` masks which docs get truncated variants."""
    docs = docs.copy()
    docs["n_words"] = docs["text"].map(n_words)
    rows = [docs.assign(length_bucket="full")]
    eligible = docs if only is None else docs[only.values]
    for b in buckets:
        sub = eligible[eligible["n_words"] >= b].copy()
        sub["text"] = sub["text"].map(lambda t, n=b: truncate_words(t, n))
        sub["n_words"] = b
        sub["length_bucket"] = str(b)
        rows.append(sub)
    out = pd.concat(rows, ignore_index=True)
    out["id"] = out["doc_id"].astype(str) + "@" + out["length_bucket"]
    return out


COLUMNS = [
    "id",
    "doc_id",
    "text",
    "label",
    "testset",
    "domain",
    "generator",
    "attack",
    "length_bucket",
    "n_words",
    "ref_pangram",
    "decoding",
    "boilerplate",
]

# Cookie/consent/privacy banners captured by web extraction. Language models have effectively memorized
# these templates, so they look extremely "machine-like" to perplexity-based detectors. The deployed
# extension extracts post text, never banners, so the report shows results with and without them.
_BOILERPLATE = re.compile(r"cookie|consent|privacy policy", re.IGNORECASE)


def _finalize(df: pd.DataFrame, name: str) -> pd.DataFrame:
    df = df.copy()
    df["testset"] = name
    for c, default in [
        ("attack", "none"),
        ("ref_pangram", np.nan),
        ("domain", "unknown"),
        ("decoding", "n/a"),
    ]:
        if c not in df:
            df[c] = default
    df["boilerplate"] = df["text"].str[:400].str.contains(_BOILERPLATE)
    df = df[COLUMNS]
    df = df[df["text"].str.strip().str.len() > 0]
    assert df["id"].is_unique, f"{name}: duplicate ids"
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------------------------- RAID


def build_raid(
    n_human_per_domain=250, n_ai_per_domain_model=12, n_attacked_per_attack=60
) -> pd.DataFrame:
    """RAID (Dugan et al., ACL 2024) train split, stratified.

    - human: n per domain
    - AI, no attack: n per (domain, generator), mixing decoding strategies as they come
    - AI, attacked: n per attack type (11 attacks), across domains/generators
    Truncated variants only for clean (non-attacked) rows.
    """
    dset = ds.dataset(RAW_DIR / "raid" / "raid" / "partial-train", format="parquet")
    meta = dset.to_table(
        columns=["id", "model", "domain", "attack", "decoding", "repetition_penalty"]
    ).to_pandas()
    # The Hub's parquet conversion covers only a prefix of train.csv: abstracts, books, news, and
    # AI-only poetry. Keep domains that have human texts.
    meta = meta[meta.domain.isin(set(meta.loc[meta.model == "human", "domain"]))]
    human = sample_per_group(
        meta[(meta.model == "human") & (meta.attack == "none")],
        ["domain"],
        n_human_per_domain,
    )
    ai_clean = sample_per_group(
        meta[(meta.model != "human") & (meta.attack == "none")],
        ["domain", "model"],
        n_ai_per_domain_model,
    )
    ai_attacked = sample_per_group(
        meta[(meta.model != "human") & (meta.attack != "none")],
        ["attack"],
        n_attacked_per_attack,
    )
    chosen = pd.concat([human, ai_clean, ai_attacked], ignore_index=True)
    texts = dset.to_table(
        columns=["id", "generation"], filter=pc.field("id").isin(chosen["id"].tolist())
    ).to_pandas()
    docs = chosen.merge(texts, on="id")
    docs = docs.rename(
        columns={"generation": "text", "model": "generator", "id": "doc_id"}
    )
    docs["doc_id"] = "raid:" + docs["doc_id"].astype(str)
    docs["label"] = (docs["generator"] != "human").astype(int)
    docs["generator"] = docs["generator"] + np.where(
        docs["label"] == 1, "/" + docs["decoding"].astype(str), ""
    )
    docs["decoding"] = np.where(
        docs["label"] == 1,
        docs["decoding"].astype(str)
        + np.where(docs["repetition_penalty"] == "yes", "+penalty", ""),
        "n/a",
    )
    return _finalize(with_length_buckets(docs, only=docs["attack"] == "none"), "raid")


# ------------------------------------------------------------------------------------ WildAI-monthly


def _wildai() -> pd.DataFrame:
    cols = [
        "id",
        "text",
        "month",
        "source",
        "topic",
        "format",
        "pangram_label",
        "pangram_fraction_ai",
        "pangram_fraction_ai_assisted",
    ]
    return (
        ds.dataset(RAW_DIR / "wildai_monthly" / "monthly_sample", format="parquet")
        .to_table(columns=cols)
        .to_pandas()
    )


def _wild_docs(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={"id": "doc_id", "topic": "domain"}).copy()
    df["doc_id"] = "wild:" + df["doc_id"].astype(str)
    df["ref_pangram"] = df["pangram_fraction_ai"] + df["pangram_fraction_ai_assisted"]
    # Common Crawl months of WildAI-monthly are not MinHash-deduplicated; drop exact repeats of the
    # same page template (normalized 300-char prefix). Done after sampling so row ids stay stable.
    key = df["text"].str.lower().str.replace(r"\s+", " ", regex=True).str[:300]
    return df[~key.duplicated(keep="first")]


def build_wild_pre2023(n=2000) -> pd.DataFrame:
    """Random English web documents captured Jan 2021 - Oct 2022 (before ChatGPT). Label 0 for all.

    This is the real-world false-positive test: diverse, messy, non-curated human web text. Capture month
    is not authorship date, but pre-ChatGPT LLM text on the web was negligible. Pangram's own label is kept
    in ref_pangram so its FPR on the same rows can be reported alongside.
    """
    df = _wildai()
    df = df[(df["month"] >= "2021-01") & (df["month"] <= "2022-10")]
    df = _wild_docs(df.sample(min(n, len(df)), random_state=SEED))
    df["label"], df["generator"] = 0, "human"
    return _finalize(with_length_buckets(df), "wild_pre2023")


def build_wild_2026(n_per_label=1000) -> pd.DataFrame:
    """Random web documents captured Jan-Aug 2026, labeled by Pangram 3.3.2 (AI vs Human; Mixed dropped).

    Labels are Pangram's predictions, not ground truth: read results as agreement with a strong commercial
    detector on modern in-the-wild text, generated by whatever models people actually use.
    """
    df = _wildai()
    df = df[(df["month"] >= "2026-01") & df["pangram_label"].isin(["AI", "Human"])]
    df = pd.concat(
        [
            g.sample(min(n_per_label, len(g)), random_state=SEED)
            for _, g in df.groupby("pangram_label")
        ]
    )
    df = _wild_docs(df)
    df["label"] = (df["pangram_label"] == "AI").astype(int)
    df["generator"] = np.where(
        df["label"] == 1, "unknown(pangram:AI)", "human(pangram:Human)"
    )
    return _finalize(with_length_buckets(df), "wild_2026")


# --------------------------------------------------------------------------------------------- AITDNA


def build_aitdna() -> pd.DataFrame:
    """AITDNA (Dycke et al., 2026) 'document' notion: real human-AI co-writing sessions.

    Label 1 if the dataset's document-level authorship is the model ('Bot'), else 0. Many label-0 texts
    still had some AI involvement; that is the point of this set (see the paper's notions of AI text).
    """
    raw = pd.read_parquet(
        RAW_DIR / "aitdna" / "document" / "test-00000-of-00001.parquet"
    )
    rows = []
    for i, r in raw.iterrows():
        segs = list(r["data"])
        text = "".join(s["text"] for s in segs)
        authors = {s["author"] for s in segs}
        meta = r["metadata"]
        rows.append(
            {
                "doc_id": f"aitdna:{i}",
                "text": text,
                "label": int("Bot" in authors),
                "domain": f"{meta['setting']}/{meta['task']}",
                "generator": meta["model"] or "human",
                "attack": "human_only" if meta["human_only"] else "cowritten",
            }
        )
    docs = pd.DataFrame(rows)
    return _finalize(with_length_buckets(docs), "aitdna")


# ---------------------------------------------------------------------------------------- MultiSocial

_MS_META = re.compile(
    r"(?i)^\s*(?:sure|here is|here's|here’s|okay|certainly)\b|as an ai|input received"
)


def build_multisocial_en(
    min_words: int = 20, ai_per_generator: int = 150
) -> pd.DataFrame:
    """MultiSocial (Macko et al., ACL 2025), English posts from Telegram, WhatsApp, Gab, Twitter and Discord.

    Human posts are real; AI posts are LLM rewrites of human posts by 7 models (GPT-3.5, Gemini 1.0,
    Mistral-7B, Vicuna-13B, Aya-101, OPT-IML-30B, Eagle-7B). Both train and test splits are used: we don't
    train on MultiSocial, and the test split alone has only ~230 English human posts of 20+ words.

    Cleaning and matching, because the raw benchmark has non-authorship tells:
    - posts under `min_words` words and rows flagged `potential_noise` are dropped (human posts are far
      shorter than AI ones; the median human post is 6 words)
    - AI meta-replies ("Sure, here is...", "As an AI...") are dropped, a leading "k:" artifact is removed,
      and markdown emphasis is stripped
    - AI posts are sampled to match the human posts' platform x length-band distribution, up to
      `ai_per_generator` per generator, so platform and length don't separate the classes
    """
    from authentic.data.mirrors import strip_markdown

    df = pd.read_csv(RAW_DIR / "multisocial" / "multisocial_anonymized.csv.gz")
    df = df[(df.language == "en") & (df.potential_noise == 0)].copy()
    df["doc_id"] = "multisocial:" + df.index.astype(str)
    df["platform"] = df.source.str.removeprefix("multisocial_")
    ai = df.label == 1
    df.loc[ai, "text"] = (
        df.loc[ai, "text"].str.replace(r"^\s*k:\s*", "", regex=True).map(strip_markdown)
    )
    df = df[~(ai & df.text.str.contains(_MS_META))]
    df["n_words"] = df.text.map(n_words)
    df = df[df.n_words >= min_words]
    df = df[~df.text.str.lower().str.strip().duplicated()]
    df["band"] = pd.cut(
        df.n_words, [0, 29, 49, 99, 10_000], labels=["20-29", "30-49", "50-99", "100+"]
    )
    humans = df[df.label == 0]
    share = humans.groupby(["platform", "band"], observed=True).size() / len(humans)
    parts = [humans]
    for _, g in df[df.label == 1].groupby("multi_label"):
        for (plat, band), w in share.items():
            cell = g[(g.platform == plat) & (g.band == band)]
            k = min(len(cell), round(w * ai_per_generator))
            parts.append(cell.sample(k, random_state=SEED))
    docs = pd.concat(parts, ignore_index=True).rename(
        columns={"multi_label": "generator"}
    )
    docs["domain"] = docs.platform
    docs = docs[["doc_id", "text", "label", "generator", "domain"]]
    return _finalize(with_length_buckets(docs), "multisocial_en")


# ------------------------------------------------------------------------------------- social mirrors


def build_social_mirrors(min_words: int = 20) -> pd.DataFrame:
    """Short pre-ChatGPT human social texts and AI mirrors of them (see authentic.data.mirrors).

    Human side: comments, reviews, forum answers, personal blog posts and bios (60-250 words). AI side: for
    each human text, a text on the same topic and at the same length from each local generator (Gemma 4
    26B-A4B, gpt-oss-20b, Ministral-3 14B), with half the generations using a repetition penalty.
    Failed generations are dropped: shorter than `min_words` (refusals, empty outputs) or never leaving the
    reasoning channel (2 of 200 gpt-oss-20b outputs).
    """
    from authentic.data.mirrors import OUT_DIR, load_generations

    humans = pd.read_parquet(OUT_DIR / "humans.parquet")
    gens = load_generations()
    if gens.empty:
        raise RuntimeError(
            "no mirror generations yet: run authentic.data.mirrors generate"
        )
    fmt = dict(zip(humans.doc_id, humans.format))
    h = humans.assign(
        doc_id="mirror:human:" + humans.doc_id.str.removeprefix("wild:"),
        label=0,
        generator="human",
        domain=humans.format,
    )
    # Drop failed generations: too short (refusals, empty) or still containing chat-template tags (gpt-oss
    # occasionally spends its whole budget in the reasoning channel and never writes a final answer).
    a = gens[
        (gens.text.map(n_words) >= min_words)
        & ~gens.text.str.contains("<|", regex=False)
    ]
    a = a.assign(
        doc_id="mirror:" + a.generator + ":" + a.human_doc_id.str.removeprefix("wild:"),
        label=1,
        domain=a.human_doc_id.map(fmt),
    )
    cols = ["doc_id", "text", "label", "generator", "domain"]
    docs = pd.concat([h[cols], a[cols + ["decoding"]]], ignore_index=True)
    return _finalize(with_length_buckets(docs), "social_mirrors")


def _workdoc_pool(linkedin: bool, min_words: int) -> pd.DataFrame:
    """Human and AI documents from the work-doc generation pool: LinkedIn posts or everything else."""
    from authentic.data.workdocs import (
        EMAIL_KIND,
        LINKEDIN_KIND,
        OUT_DIR,
        clean_post,
        email_body,
        linkedin_test_ids,
        load_generations,
    )

    humans = pd.read_parquet(OUT_DIR / "humans.parquet")
    gens = load_generations()
    if gens.empty:
        raise RuntimeError(
            "no work-doc generations yet: run authentic.data.workdocs generate"
        )
    humans = humans[(humans.kind == LINKEDIN_KIND) == linkedin]
    if linkedin:  # posts by authors who moved to training stay in the pool table but leave the test set
        humans = humans[humans.doc_id.isin(linkedin_test_ids())]
    gens = gens[gens.human_doc_id.isin(set(humans.doc_id))]
    kind = dict(zip(humans.doc_id, humans.kind))
    prefix = "linkedin:" if linkedin else "work:"
    h = humans.assign(
        doc_id=prefix + "human:" + humans.doc_id.str.removeprefix("wild:"),
        label=0,
        generator="human",
        domain=humans.kind,
    )
    # Drop generations that fail authentic.data.gates: unfilled "[Company Name]" slots (no real poster would
    # leave them in, and they hand detectors a trivial tell), an email address the human text didn't have
    # (invented, or the account email the CLI puts in context), refusals, wrong lengths, unchanged edits,
    # copies of the source and near-duplicates. Chat framing ("Here's a polished version:") is stripped on load.
    a = gens[(gens.text.map(n_words) >= min_words) & gens.keep]
    a = a.assign(
        doc_id=prefix + a.generator + ":" + a.human_doc_id.str.removeprefix("wild:"),
        label=1,
        domain=a.human_doc_id.map(kind),
        attack=np.where(a.workflow == "polish", "ai_polish", "none"),
        decoding=a.workflow,  # how the text was produced: brief / notes / polish
    )
    cols = ["doc_id", "text", "label", "generator", "domain"]
    docs = pd.concat([h[cols], a[cols + ["attack", "decoding"]]], ignore_index=True)
    docs["attack"] = docs["attack"].fillna("none")
    docs["decoding"] = docs["decoding"].fillna("n/a")
    email = docs.domain == EMAIL_KIND
    docs.loc[email, "text"] = docs.loc[email, "text"].map(email_body)
    if linkedin:  # same spacing cleanup on both sides
        docs["text"] = docs.text.map(clean_post)
    return docs


def build_linkedin(min_words: int = 50) -> pd.DataFrame:
    """300 LinkedIn influencer posts (Kaggle scrape, posted 2016 to Feb 2021, 75-210 words) from 25 test-only
    authors, 12 each (authentic.data.splits, rule 6), and one AI post per human post per test generator: from a brief, from notes, or polishing the
    human post ("ai_polish"). Slices at 50 and 100 words: feed posts are short."""
    docs = _workdoc_pool(linkedin=True, min_words=min_words)
    return _finalize(with_length_buckets(docs, buckets=(50, 100)), "linkedin")


def build_work_docs(min_words: int = 50) -> pd.DataFrame:
    """Pre-ChatGPT organizational and professional documents vs. frontier-model documents on the same briefs.

    See authentic.data.workdocs. Human side: company announcements, "About us" pages, professional blog posts,
    explainer articles and documentation pages (150-900 words). AI side: one document per human document per
    generator, from a brief (`attack` "none"), from terse notes ("none"), or by polishing the human text
    itself ("ai_polish": AI-assisted, label 1). Length slices are 100 and 200 words, the lengths at which a
    reader is already invested in a post or document.
    """
    docs = _workdoc_pool(linkedin=False, min_words=min_words)
    return _finalize(with_length_buckets(docs, buckets=(100, 200)), "work_docs")


def build_humanized() -> pd.DataFrame:
    """AI documents rewritten to read as human-written (authentic.data.humanize),
    their sources, and the humans of the two test sets they came from. Rewrites: `attack` "humanized",
    `decoding` the rewriting model, `generator` the source's generator. Sources keep their own doc ids, so a
    rewrite pairs with its source through `source_doc_id` in its id. Slices at 100 words and full length."""
    from authentic.data.humanize import SOURCE_SETS, load_rewrites, select

    src = select()
    rw = load_rewrites()
    if rw.empty:
        raise RuntimeError("no rewrites yet: run authentic.data.humanize generate")
    rw = rw[rw.keep]
    full = {name: load(name).query("length_bucket == 'full'") for name in SOURCE_SETS}
    cols = ["doc_id", "text", "label", "generator", "domain", "attack", "decoding"]
    humans = pd.concat([d[d.label == 0] for d in full.values()])[cols]
    sources = src.assign(label=1, attack="none", decoding="source")[cols]
    rewrites = rw.assign(
        doc_id="humanized:" + rw.humanizer + ":" + rw.source_id,
        label=1,
        attack="humanized",
        decoding=rw.humanizer,
    )[cols]
    docs = pd.concat([humans, sources, rewrites], ignore_index=True)
    return _finalize(with_length_buckets(docs, buckets=(100,)), "humanized")


def build_learner_english(min_words: int = 75) -> pd.DataFrame:
    """False positives on English learners (data/raw: PELIC, ICNALE written essays, ELLIPSE (CC BY 4.0, from
    Kaggle), the Liang et al. TOEFL set),
    with native controls: ICNALE's native-speaker essays (`icnale-native`) and Liang's US college essays. The one
    AI side is Liang's 91 TOEFL essays polished by GPT-4 (`attack` "ai_polish"), the set's only label-1 rows."""
    import json

    raw = RAW_DIR
    pelic = pd.read_csv(
        raw / "pelic" / "PELIC_compiled.csv", usecols=["answer_id", "text", "version"]
    )
    pelic = pelic[pelic.version == 1].dropna(subset=["text"])
    parts = [
        pd.DataFrame(
            {
                "doc_id": "pelic:" + pelic.answer_id.astype(str),
                "text": pelic.text,
                "domain": "pelic",
                "label": 0,
            }
        )
    ]
    rows = []
    for f in sorted(
        (raw / "icnale" / "ICNALE_WE_2.6" / "WE_0_Unclassified_Unmerged").glob("*.txt")
    ):
        region = f.stem.split("_")[1]
        text = f.read_text(encoding="utf-8-sig", errors="replace").strip()
        rows.append(
            {
                "doc_id": "icnale:" + f.stem,
                "text": text,
                "label": 0,
                "domain": "icnale-native" if region == "ENS" else "icnale",
            }
        )
    parts.append(pd.DataFrame(rows))
    ell = pd.read_csv(
        raw / "ellipse" / "ELLIPSE_Final_github.csv",
        usecols=["text_id_kaggle", "full_text"],
    )
    parts.append(
        pd.DataFrame(
            {
                "doc_id": "ellipse:" + ell.text_id_kaggle.astype(str),
                "text": ell.full_text,
                "domain": "ellipse",
                "label": 0,
            }
        )
    )
    liang = pd.DataFrame(
        json.loads((raw / "liang_toefl" / "all_data.json").read_text())
    )
    keep = {
        "Real TOEFL": ("toefl", 0, "none"),
        "Real College Essays": ("college-essays", 0, "none"),
        "Fake TOEFL - GPT4 - PE": ("toefl", 1, "ai_polish"),
    }
    liang = liang[liang.name.isin(keep)].reset_index(drop=True)
    parts.append(
        pd.DataFrame(
            {
                "doc_id": [
                    f"liang:{keep[n][0]}:{keep[n][2]}:{i}"
                    for i, n in enumerate(liang.name)
                ],
                "text": liang.text,
                "domain": [keep[n][0] for n in liang.name],
                "label": [keep[n][1] for n in liang.name],
                "attack": [keep[n][2] for n in liang.name],
                "generator": ["gpt-4" if keep[n][1] else "human" for n in liang.name],
            }
        )
    )
    docs = pd.concat(parts, ignore_index=True)
    docs["generator"] = docs["generator"].fillna("human")
    docs = docs[docs.text.map(n_words) >= min_words]
    return _finalize(with_length_buckets(docs, buckets=(100,)), "learner_english")


def build_fineweb_2020(n: int = 50_000) -> pd.DataFrame:
    """Web text from Common Crawl's CC-MAIN-2020-50 (FineWeb, ODC-By), crawled in late 2020: humans only, for low
    false-positive rates. 90 row groups of one shard, drawn at random (data/raw/fineweb_2020), then documents of
    75-900 words, `n` of them by seed. Pre-ChatGPT, but not free of machine text: 2020 web spam includes
    template and spun pages."""
    f = RAW_DIR / "fineweb_2020" / "CC-MAIN-2020-50_000_00000_sample90.parquet"
    df = pd.read_parquet(f, columns=["id", "text", "url"])
    df["w"] = df.text.map(n_words)
    df = df[(df.w >= 75) & (df.w <= 900)].sample(n, random_state=SEED)
    docs = pd.DataFrame(
        {
            "doc_id": "fineweb:" + df.id,
            "text": df.text,
            "label": 0,
            "generator": "human",
            "domain": df.url.str.extract(r"\.([a-z]+)(?:/|$)", expand=False).fillna(
                "web"
            ),
        }
    )
    return _finalize(with_length_buckets(docs, buckets=(100,)), "fineweb_2020")


def build_gede() -> pd.DataFrame:
    """GEDE (Gehring & Paaßen 2025; data/raw/gede, SQLite): student essays (AAE, PERSUADE 2.0, BAWE) and LLM
    essays at several levels of human contribution, from GPT-4o-mini and Llama-3.3-70B. `attack` is how the AI
    text was made: `task` (from the task alone), `summary` (from a summary of a human essay), `improve-human`
    (light edit of a human essay), `rewrite-human` (rewrite of one), `rewrite-llm` and `dipper` (an LLM rewrite or
    DIPPER paraphrase of generated text: humanizer-style attacks). All AI rows are label 1."""
    import re as _re
    import sqlite3

    con = sqlite3.connect(RAW_DIR / "gede" / "database.db")
    a = pd.read_sql(
        "select a.id, a.answer, a.is_human, j.prompt_mode, j.model, d.name as dataset from answers a "
        "join questions q on a.question_id = q.id join datasets d on q.dataset_id = d.id "
        "left join jobs j on a.job_id = j.id",
        con,
    )
    a = a[a.answer.fillna("").str.strip().str.len() > 0]

    def mode(m):
        if m is None:
            return "none"
        if m.startswith("dipper"):
            return "dipper"
        if _re.fullmatch(r"rewrite-\d+", m):
            return "rewrite-llm"
        return m

    docs = pd.DataFrame(
        {
            "doc_id": "gede:" + a.id.astype(str),
            "text": a.answer,
            "label": 1 - a.is_human.astype(int),
            "domain": a.dataset,
            "attack": [
                mode(m) if not h else "none" for m, h in zip(a.prompt_mode, a.is_human)
            ],
            "generator": [
                ("human" if h else (m or "unknown").split("/")[-1])
                for m, h in zip(a.model, a.is_human)
            ],
        }
    )
    docs = docs[docs.text.map(n_words) >= 50]
    return _finalize(with_length_buckets(docs, buckets=(100,)), "gede")


def build_opai_bench(per_cell: int = 300) -> pd.DataFrame:
    """OpAI-Bench test split (Bsharat et al. 2026, Apache-2.0; data/raw/opai_bench): human documents in four
    domains, then nine versions each, progressively edited by AI (polish, paraphrase, style, compress, expand)
    from GPT-5.4, GPT-5.4-nano, Gemini 2.5 Flash and Qwen3-8B. Every unedited version (v0, label 0), and up to
    `per_cell` edited versions per edit operation and version (label 1: any AI characters). `decoding` is the
    version; `ref_pangram` is unused."""
    import glob

    o = pd.concat(
        pd.read_parquet(
            f,
            columns=[
                "record_id",
                "domain",
                "generator",
                "edit_operation",
                "version_index",
                "text",
                "ai_char_ratio",
            ],
        )
        for f in sorted(glob.glob(str(RAW_DIR / "opai_bench" / "test" / "*.parquet")))
    )
    human = o[o.ai_char_ratio == 0].drop_duplicates("text")
    ai = sample_per_group(
        o[o.ai_char_ratio > 0], ["edit_operation", "version_index"], per_cell
    )
    docs = pd.concat([human, ai], ignore_index=True)
    docs = pd.DataFrame(
        {
            "doc_id": "opai:" + docs.record_id,
            "text": docs.text,
            "label": (docs.ai_char_ratio > 0).astype(int),
            "domain": docs.domain,
            "generator": np.where(docs.ai_char_ratio > 0, docs.generator, "human"),
            "attack": np.where(docs.ai_char_ratio > 0, docs.edit_operation, "none"),
            "decoding": "v" + docs.version_index.astype(str),
        }
    )
    return _finalize(with_length_buckets(docs, buckets=(100,)), "opai_bench")


BUILDERS: dict[str, Callable[[], pd.DataFrame]] = {
    "raid": build_raid,
    "wild_pre2023": build_wild_pre2023,
    "wild_2026": build_wild_2026,
    "aitdna": build_aitdna,
    "multisocial_en": build_multisocial_en,
    "social_mirrors": build_social_mirrors,
    "work_docs": build_work_docs,
    "linkedin": build_linkedin,
    "humanized": build_humanized,
    "learner_english": build_learner_english,
    "fineweb_2020": build_fineweb_2020,
    "gede": build_gede,
    "opai_bench": build_opai_bench,
}


def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(EVAL_DIR / f"{name}.parquet")


def main() -> None:
    p = argparse.ArgumentParser(description="Build the test sets")
    p.add_argument("names", nargs="*", default=list(BUILDERS))
    args = p.parse_args()
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    for name in args.names:
        df = BUILDERS[name]()
        df.to_parquet(EVAL_DIR / f"{name}.parquet", index=False)
        print(f"{name}: {len(df)} rows, {df['doc_id'].nunique()} docs")
        print(
            df.groupby(["length_bucket", "label"])
            .size()
            .unstack(fill_value=0)
            .to_string(),
            "\n",
        )


if __name__ == "__main__":
    main()
