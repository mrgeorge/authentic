"""AI text from other people's pipelines, with human text to match (v1-c).

    uv run python -m authentic.data.external

v1-b, trained on our pipeline alone, caught 99% of its AI text and 28% of other pipelines'. This builds a
second pool from two public detection sets, downloaded to data/raw/ and never redistributed:
- **MAGE** (`yaful/MAGE`, Apache-2.0), train split;
- **M4GT**, as packaged in `Jinyan1/COLING_2025_MGT_en` (no license stated), train split. That package's MAGE
  part duplicates the original, and its HC3 part has no AI text outside OpenAI, so neither is used.

Their rows can't be used as shipped:
- **OpenAI models are dropped** (splits rule 5). Models are listed by name and an unknown one is an error.
- **MAGE's non-OpenAI AI texts are all continuations that repeat the human prompt,** usually 30 words, under
  the AI label. The repeated part is cut by matching it to the human original; humans lose an opening of the
  same length, so starting mid-document says nothing about the label.
- **AI rows that still copy human rows** (two 13-word runs) are dropped, as are duplicates, texts found under
  both labels, and anything that shares passages or text with a test set.
- **Sources that fail the shortcut audit are dropped** (`python -m authentic.eval.shortcuts --external`).
- **Length differs by label** inside most sources, so each source contributes the same number of human and AI
  texts in every length bin (20% wide).

Validation holds out whole sources and whole generators, so checkpoints are selected on pipelines the model
didn't train on, without looking at RAID, MultiSocial or the other test sets. Writes
data/external/{train,val}.parquet and stats.json, with the columns of data/train.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from authentic import DATA_DIR, EVAL_DIR, RAW_DIR
from authentic.data import splits
from authentic.data.trainset import COLUMNS, MIN_WORDS

OUT = DATA_DIR / "external"
SEED = 20261122
PAIRS = {"train": 20_000, "val": 2_500}
LENGTH_STEP = 1.2
VAL_HUMAN_SHARE = 0.15

OPENAI = {
    "gpt-3.5-trubo",  # sic, in MAGE
    "gpt-3.5-turbo",
    "text-davinci-002",
    "text-davinci-003",
    "davinci",
    "gpt4",
    "gpt4o",
}
FAMILY = {
    **dict.fromkeys(("7B", "13B", "30B", "65B", "llama3-8b", "llama3-70b"), "meta-llama"),
    **dict.fromkeys(("opt_125m", "opt_350m", "opt_1.3b", "opt_2.7b", "opt_6.7b", "opt_13b", "opt_30b"), "meta-opt"),
    **dict.fromkeys(("opt_iml_max_1.3b", "opt_iml_30b"), "meta-opt"),
    **dict.fromkeys(("flan_t5_small", "flan_t5_base", "flan_t5_large", "flan_t5_xl", "flan_t5_xxl"), "google"),
    **dict.fromkeys(("gemma-7b-it", "gemma2-9b-it"), "google"),
    **dict.fromkeys(("t0_3b", "t0_11b", "bloom_7b", "bloomz"), "bigscience"),
    **dict.fromkeys(("gpt_j", "gpt_neox"), "eleutherai"),
    **dict.fromkeys(("dolly", "dolly-v2-12b"), "databricks"),
    "GLM130B": "zhipu",
    "mixtral-8x7b": "mistral",
    "cohere": "cohere",
}  # fmt: skip
HELD_OUT_MODELS = {"GLM130B", "cohere"}
HELD_OUT_SOURCES = {"mage:cmv", "m4gt:peerread"}
# The audit's limits, set before it first ran: layout 0.55, edges 0.90, skeleton 0.95 AUROC, 100 pairs.
EXCLUDED_SOURCES = {
    "m4gt:wikihow": "skeleton probe 0.960 on canonical text",
    "mage:hswag": "2 pairs are left once lengths match",
}

_WORD = re.compile(r"\w+")
_SOURCE = re.compile(
    r"^(?P<source>.+?)_(?:human|machine_(?P<mode>continuation|topical|specified)_(?P<model>.+))$"
)
KEY_WORDS = 10  # a continuation is matched to its original on this many opening words


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def key(text: str) -> str:
    return hashlib.sha1("".join(words(text)).encode()).hexdigest()[:16]


def keep_model(model: str) -> bool:
    """False for OpenAI models. An unknown name is an error, so a new one can't slip through."""
    if model in OPENAI:
        return False
    if model not in FAMILY:
        raise ValueError(f"unknown generator {model!r}: add it to FAMILY or OPENAI")
    return True


def repeated_prompt(text: str, originals: dict) -> tuple[int, str] | None:
    """(number of words repeated, the original's key) if `text` opens like one of `originals`."""
    ws = words(text)
    best = None
    for other, group in originals.get(tuple(ws[:KEY_WORDS]), ()):
        k = 0
        while k < min(len(ws), len(other)) and ws[k] == other[k]:
            k += 1
        if best is None or k > best[0]:
            best = (k, group)
    return best


def cut(text: str, k: int) -> str:
    """`text` after its first `k` words, starting at the next whitespace."""
    if k == 0:
        return text
    for i, m in enumerate(_WORD.finditer(text)):
        if i == k - 1:
            rest = text[m.end() :].split(maxsplit=1)
            if not rest:
                return ""
            # The token the cut landed in ("word," or "don't") goes with the prompt.
            if not text[m.end()].isspace():
                return rest[1] if len(rest) > 1 else ""
            return text[m.end() :].lstrip()
    return ""


def _read(*paths) -> pd.DataFrame:
    return pd.concat(
        [pq.ParquetFile(p).read().to_pandas() for p in paths], ignore_index=True
    )


def load_mage(rng: np.random.Generator, stats: Counter) -> pd.DataFrame:
    raw = _read(RAW_DIR / "mage" / "0000.parquet")
    parts = raw.src.str.extract(_SOURCE)
    if parts.source.isna().any():
        raise ValueError("unrecognized MAGE source")
    human = parts.model.isna().to_numpy()
    if not (human == (raw.label == 1).to_numpy()).all():
        raise ValueError("MAGE labels don't match its sources")

    originals = defaultdict(lambda: defaultdict(list))
    for source, text in zip(parts.source[human], raw.text[human], strict=True):
        ws = words(text)
        if len(ws) >= KEY_WORDS:
            originals[source][tuple(ws[:KEY_WORDS])].append((ws, key(text)))

    rows, lengths = [], defaultdict(list)
    for text, (source, mode, model) in zip(
        raw.text[~human],
        parts[["source", "mode", "model"]][~human].itertuples(index=False),
        strict=True,
    ):
        if not keep_model(model):
            stats["openai"] += 1
            continue
        if mode != "continuation":
            raise ValueError(f"MAGE {mode} text from {model}: not handled")
        if (hit := repeated_prompt(text, originals[source])) is None:
            stats["mage_no_original"] += 1
            continue
        k, group = hit
        rest = cut(text, k)
        if repeated_prompt(
            rest, originals[source]
        ):  # the model went on to repeat a human opening
            stats["mage_repeats_original"] += 1
            continue
        lengths[source].append(k)
        rows.append((f"mage:{source}", rest, text, 1, model, "continuation", group))
    for source, text in zip(parts.source[human], raw.text[human], strict=True):
        if not lengths[source]:
            continue
        k = int(rng.choice(lengths[source]))
        rows.append(
            (f"mage:{source}", cut(text, k), text, 0, "human", "human", key(text))
        )
    return pd.DataFrame(
        rows,
        columns=[
            "source",
            "text",
            "original",
            "label",
            "generator",
            "workflow",
            "group",
        ],
    )


def load_m4gt(stats: Counter) -> pd.DataFrame:
    paths = [RAW_DIR / "coling2025" / f"{i:04d}.parquet" for i in range(2)]
    raw = _read(*paths)
    raw = raw[raw.source == "m4gt"]
    human = raw.model == "human"
    if not (human == (raw.label == 0)).all():
        raise ValueError("M4GT labels don't match its models")
    kept = human | raw.model.map(lambda m: m == "human" or keep_model(m))
    stats["openai"] += int((~kept).sum())
    d = raw[kept]
    return pd.DataFrame(
        {
            "source": "m4gt:" + d.sub_source,
            "text": d.text,
            "original": d.text,
            "label": d.label.astype(int),
            "generator": d.model,
            "workflow": np.where(human[kept], "human", "prompted"),
            "group": d.text.map(key),
        }
    ).reset_index(drop=True)


def drop_contaminated(d: pd.DataFrame, stats: Counter) -> pd.DataFrame:
    d = d.assign(n_words=[len(words(t)) for t in d.text])
    short = d.n_words < MIN_WORDS
    stats["short"] += int(short.sum())
    d = d[~short]

    d = d.assign(key=d.text.map(key))
    mixed = d.groupby("key").label.transform("nunique") > 1
    stats["both_labels"] += int(mixed.sum())
    d = d[~mixed]
    repeat = d.key.duplicated()
    stats["duplicate"] += int(repeat.sum())
    d = d[~repeat].reset_index(drop=True)

    bad = np.zeros(len(d), bool)
    for _, s in d.groupby("source"):
        human, ai = s[s.label == 0], s[s.label == 1]
        if human.empty or ai.empty:
            continue
        ref = np.unique(np.concatenate([splits.gram_hashes(t) for t in human.original]))
        bad[ai.index] = splits.shared_runs(ai.text, ref) >= splits.OVERLAP_MIN
    stats["copies_human"] += int(bad.sum())
    d = d[~bad]

    tested, test_ai = set(), []
    for p in sorted(EVAL_DIR.glob("*.parquet")):
        test = pd.read_parquet(p, columns=["text", "label", "length_bucket"])
        tested |= set(test.text.map(splits.text_key))
        test_ai += test.text[
            (test.label == 1) & (test.length_bucket == "full")
        ].tolist()
    leak = d.text.map(splits.text_key).isin(tested) | d.original.map(
        splits.text_key
    ).isin(tested)
    leak |= splits.test_overlap(d.original) >= splits.OVERLAP_MIN
    # splits only knows the test humans; public pools can share passages with the AI side too.
    if test_ai:
        ref = np.unique(np.concatenate([splits.gram_hashes(t) for t in test_ai]))
        leak |= splits.shared_runs(d.text, ref) >= splits.OVERLAP_MIN
    stats["test_overlap"] += int(leak.sum())
    return d[~leak].reset_index(drop=True)


def assign_split(d: pd.DataFrame) -> pd.Series:
    """train, val or unused.

    Validation is the held-out sources and generators, with held-back humans from the other sources. An AI text
    whose original was held back trains nothing, so an original and its continuation stay on one side.
    """
    held_source = d.source.isin(HELD_OUT_SOURCES)
    held_model = d.generator.isin(HELD_OUT_MODELS)
    held_group = d.group.map(lambda g: int(g[:8], 16) / 0xFFFFFFFF < VAL_HUMAN_SHARE)
    val = held_source | held_model | ((d.label == 0) & held_group)
    out = pd.Series("train", index=d.index)
    out[val] = "val"
    out[(d.label == 1) & held_group & ~val] = "unused"
    out[
        (d.label == 1)
        & held_model
        & ~held_source
        & ~held_group
        & (d.workflow == "continuation")
    ] = "unused"
    return out


def match_lengths(
    d: pd.DataFrame, pairs: int, rng: np.random.Generator
) -> pd.DataFrame:
    """Up to `pairs` human and AI texts each, equal in every (source, length bin), spread over sources and models."""
    d = d.assign(
        bin=np.floor(np.log(d.n_words.clip(lower=1)) / np.log(LENGTH_STEP)).astype(int),
        order=rng.random(len(d)),
    ).sort_values("order")
    # Rank within model first, so every bin takes its models in turn.
    d["turn"] = d.groupby(["source", "bin", "label", "generator"]).cumcount()
    d = d.sort_values(["turn", "order"])
    d["nth"] = d.groupby(["source", "bin", "label"]).cumcount()
    counts = pd.crosstab([d.source, d["bin"]], d.label).reindex(
        columns=[0, 1], fill_value=0
    )
    room = counts.min(axis=1)
    d = d[
        d.nth < room.reindex(pd.MultiIndex.from_frame(d[["source", "bin"]])).to_numpy()
    ]

    available = room.groupby(level=0).sum()
    lo, hi = 0, int(available.max())
    while lo < hi:  # the smallest per-source cap that reaches `pairs`
        cap = (lo + hi) // 2
        if available.clip(upper=cap).sum() >= pairs:
            hi = cap
        else:
            lo = cap + 1
    slots = d[d.label == 0][["source", "bin", "nth", "order"]].sort_values("order")
    slots = slots[slots.groupby("source").cumcount() < lo].head(pairs)
    return d.merge(slots[["source", "bin", "nth"]], on=["source", "bin", "nth"])


def build() -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(SEED)
    dropped: Counter = Counter()
    d = pd.concat([load_mage(rng, dropped), load_m4gt(dropped)], ignore_index=True)
    excluded = d.source.isin(EXCLUDED_SOURCES.keys())
    dropped["excluded_source"] += int(excluded.sum())
    d = drop_contaminated(d[~excluded], dropped)
    d["split"] = assign_split(d)
    rows = pd.concat(
        [
            match_lengths(d[d.split == s], n, rng).assign(split=s)
            for s, n in PAIRS.items()
        ],
        ignore_index=True,
    )
    shared = set(rows.group[rows.split == "train"]) & set(
        rows.group[rows.split == "val"]
    )
    if shared:
        raise ValueError(f"{len(shared)} originals on both sides of the split")
    rows = rows.assign(
        id="ext:" + rows.source + ":" + rows.key,
        kind="ext:" + rows.source,
        family=rows.generator.map(FAMILY).fillna("human"),
        style=None,
        edit_type=None,
        change=np.nan,
        human_doc_id=None,
    )
    if rows.family[rows.label == 1].eq("human").any() or rows.id.duplicated().any():
        raise ValueError("bad family or duplicate id")
    stats = {
        "dropped": dict(dropped),
        "excluded": EXCLUDED_SOURCES,
        "held_out": {
            "models": sorted(HELD_OUT_MODELS),
            "sources": sorted(HELD_OUT_SOURCES),
        },
        "rows": {
            s: {"human": int((x.label == 0).sum()), "ai": int((x.label == 1).sum())}
            for s, x in rows.groupby("split")
        },
        "by_source": {
            s: (x[x.label == 1].source.value_counts().sort_index().to_dict())
            for s, x in rows.groupby("split")
        },
        "by_generator": {
            s: x[x.label == 1].generator.value_counts().to_dict()
            for s, x in rows.groupby("split")
        },
    }
    return rows[COLUMNS].sort_values("id", kind="stable").reset_index(drop=True), stats


def main() -> None:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    rows, stats = build()
    OUT.mkdir(parents=True, exist_ok=True)
    for s in PAIRS:
        rows[rows.split == s].reset_index(drop=True).to_parquet(OUT / f"{s}.parquet")
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
