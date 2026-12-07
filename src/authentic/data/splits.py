"""Train / validation / test splits, fixed before any training data exists.

Rules:
1. **No test document trains.** Every human document in any test set under data/eval is excluded from the
   training pool, matched by id and by a normalized text key (catches the same page recrawled under another id).
2. **No test website trains.** Web documents are grouped by registered domain, and any domain that appears in a
   test set is excluded from training, so a site's house style can't leak from train to test.
3. **Validation is split by group too:** 10% of domains (web) or documents (proposals, emails), by hash.
4. **No shared passages.** A training document that shares two or more 13-word runs with any test human (the
   GPT-3/Pile decontamination rule, as Greyscope uses) is excluded too, catching reposts and quoted pages the id and
   text-key checks miss. See `test_overlap`; generation and training filter on it, so pool positions stay fixed.
5. **Held-out generator family.** OpenAI models (GPT-6.1 Sol, GPT-5.5, gpt-oss) never generate training data; they appear only
   in test sets. See `TEST_ONLY_FAMILIES` and authentic.data.workdocs.GENERATORS.
6. **LinkedIn by author.** The Kaggle influencer posts are split by author: 25 authors are test-only and the rest
   can train (10% of them for validation), so no author's voice appears on both sides. See
   authentic.data.workdocs.linkedin_posts.
"""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from authentic import DATA_DIR, RAW_DIR

TEST_ONLY_FAMILIES = {"openai"}
VAL_SHARE = 0.10

# Second-level labels that sit under a country code ("example.co.uk"); enough for grouping, not a full PSL.
_SLD = {"co", "com", "org", "net", "ac", "gov", "edu", "or", "ne", "go"}


def registered_domain(url: str) -> str:
    host = (urlparse(url).hostname or "").lower().removeprefix("www.")
    parts = host.split(".")
    if len(parts) >= 3 and parts[-2] in _SLD and len(parts[-1]) == 2:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def text_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()[:300]


_INNER = re.compile(r"(<urn:uuid:[^>]+>|(?:rfc|pep|kep|enron):\S+)$")


def inner_id(doc_id: str) -> str:
    """Strip test-set prefixes ("work:human:", "mirror:human:", "wild:") down to the source document id."""
    m = _INNER.search(doc_id)
    return m.group(1) if m else doc_id


def test_humans() -> pd.DataFrame:
    """Every human document in every test set: source id and text key."""
    rows = []
    for p in sorted((DATA_DIR / "eval").glob("*.parquet")):
        d = pd.read_parquet(p, columns=["doc_id", "label", "text", "length_bucket"])
        d = d[(d.label == 0) & (d.length_bucket == "full")]
        rows.append(
            pd.DataFrame(
                {
                    "src_id": d.doc_id.map(inner_id),
                    "key": d.text.map(text_key),
                    "testset": p.stem,
                }
            )
        )
    # Human sides of generation pools that feed test sets, even rows a builder later filtered out.
    for p in (
        DATA_DIR / "gen" / "workdocs" / "humans.parquet",
        DATA_DIR / "gen" / "mirrors" / "humans.parquet",
    ):
        if p.exists():
            d = pd.read_parquet(p, columns=["doc_id", "text"])
            rows.append(
                pd.DataFrame(
                    {
                        "src_id": d.doc_id.map(inner_id),
                        "key": d.text.map(text_key),
                        "testset": p.parent.name,
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


OVERLAP_N, OVERLAP_MIN = 13, 2
_WORD = re.compile(r"\w+")


def gram_hashes(text: str, n: int = OVERLAP_N) -> np.ndarray:
    ws = _WORD.findall(text.lower())
    return np.unique(
        np.fromiter(
            (hash(tuple(ws[i : i + n])) for i in range(len(ws) - n + 1)), dtype=np.int64
        )
    )


@lru_cache(maxsize=1)
def _test_grams() -> np.ndarray:
    texts = []
    for p in sorted((DATA_DIR / "eval").glob("*.parquet")):
        d = pd.read_parquet(p, columns=["label", "text", "length_bucket"])
        texts += d.text[(d.label == 0) & (d.length_bucket == "full")].tolist()
    for p in (
        DATA_DIR / "gen" / "workdocs" / "humans.parquet",
        DATA_DIR / "gen" / "mirrors" / "humans.parquet",
    ):
        if p.exists():
            d = pd.read_parquet(p, columns=["doc_id", "text"])
            if (
                "workdocs" in p.parts
            ):  # LinkedIn posts by authors who moved to training aren't test text
                from authentic.data.workdocs import linkedin_test_ids

                d = d[
                    ~d.doc_id.str.startswith("linkedin:")
                    | d.doc_id.isin(linkedin_test_ids())
                ]
            texts += d.text.tolist()
    return np.unique(np.concatenate([gram_hashes(t) for t in texts]))


def test_overlap(texts) -> np.ndarray:
    """Number of distinct 13-word runs each text shares with any test human (exclude at >= OVERLAP_MIN)."""
    return shared_runs(texts, _test_grams())


def shared_runs(texts, ref: np.ndarray) -> np.ndarray:
    """Number of distinct 13-word runs each text shares with `ref`, a sorted array from `gram_hashes`."""
    out = []
    for t in texts:
        g = gram_hashes(t)
        if not len(g) or not len(ref):
            out.append(0)
            continue
        idx = np.searchsorted(ref, g).clip(max=len(ref) - 1)
        out.append(int((ref[idx] == g).sum()))
    return np.array(out, dtype=int)


def wildai_urls(ids: set[str]) -> dict[str, str]:
    t = ds.dataset(
        RAW_DIR / "wildai_monthly" / "monthly_sample", format="parquet"
    ).to_table(columns=["id", "url"])
    df = t.to_pandas()
    df = df[df["id"].astype(str).isin(ids)]
    return dict(zip(df["id"].astype(str), df["url"].astype(str), strict=True))


def test_domains(test: pd.DataFrame) -> set[str]:
    urls = wildai_urls(set(test.src_id[test.src_id.str.startswith("<urn")]))
    return {registered_domain(u) for u in urls.values()} - {""}


def _hash01(s: str) -> float:
    return int(hashlib.sha1(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def assign(pool: pd.DataFrame) -> pd.DataFrame:
    """Drop test leakage from a candidate training pool and add a `split` column (train / val).

    `pool` needs doc_id, text and url (empty for non-web documents).
    """
    test = test_humans()
    domains = test_domains(test)
    src = pool.doc_id.map(inner_id)
    dom = pool.url.fillna("").map(lambda u: registered_domain(u) if u else "")
    leak = (
        src.isin(set(test.src_id))
        | pool.text.map(text_key).isin(set(test.key))
        | dom.isin(domains)
    )
    out = pool[~leak].copy()
    group = dom[~leak].where(dom[~leak] != "", out.doc_id)
    out["group"] = group
    out["split"] = ["val" if _hash01(g) < VAL_SHARE else "train" for g in group]
    print(
        f"splits: {int(leak.sum())} candidates dropped as test leakage "
        f"({int(src.isin(set(test.src_id)).sum())} by id, {int(dom.isin(domains).sum())} by domain); "
        f"{(out.split == 'train').sum()} train, {(out.split == 'val').sum()} val"
    )
    return out
