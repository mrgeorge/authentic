"""Assemble the training and validation sets from the training pool (`make data`).

- **Humans** (label 0): every document in the training pool (`workdocs select --pool train`) except those that
  share passages with a test human (authentic.data.splits, rule 4).
- **AI** (label 1): every training generation that passes the quality gates (authentic.data.gates, via
  `workdocs.load_generations("train")`): no refusals, unfilled slots, invented email addresses, wrong lengths,
  copies of the source, unchanged edits or near-duplicates.
- **Round 2** (authentic.data.round2, from data version 3): more polished drafts, splices (an AI passage inside a
  human document) and 75-150-word short posts, under the same gates plus splice-specific ones. A human can have a
  round-1 row and a round-2 row, so round-2 ids also carry the workflow (`generator:workflow:human_doc_id`), and
  a round-2 polished draft or short post that near-duplicates a round-1 row is dropped.
- Each AI row takes its human source's split and group, so a source document and its rewrites never straddle
  train and validation.
- Text gets the same normalization as the test sets: a leading "Subject:" line goes on every kind, emails lose headers, sign-offs and line layout on both
  sides, LinkedIn posts get the same spacing cleanup, and markdown emphasis and headings are stripped from
  generations on load.

Generation is append-only and cached, so this can run while generators are still writing: rerun it when they
finish. Writes data/train/{train,val}.parquet and data/train/stats.json.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter

import numpy as np
import pandas as pd

from authentic import DATA_DIR
from authentic.data import gates, round2, workdocs
from authentic.data.splits import OVERLAP_MIN, TEST_ONLY_FAMILIES, test_overlap
from authentic.eval.testsets import n_words

OUT = DATA_DIR / "train"
MIN_WORDS = 50  # the training pool's shortest humans (LinkedIn) have 50
COLUMNS = [
    "id", "text", "label", "split", "group", "kind", "generator", "family", "workflow", "style", "edit_type",
    "change", "human_doc_id", "round", "n_words",
]  # fmt: skip


_SUBJECT = re.compile(r"^\s*subject:[^\n]*\n+", re.IGNORECASE)


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    # Some models write an announcement as an email; no human page opens with "Subject:", so it would be a tell.
    df["text"] = df.text.str.replace(_SUBJECT, "", n=1, regex=True)
    email = df.kind == workdocs.EMAIL_KIND
    df.loc[email, "text"] = df.loc[email, "text"].map(workdocs.email_body)
    post = df.kind == workdocs.LINKEDIN_KIND
    df.loc[post, "text"] = df.loc[post, "text"].map(workdocs.clean_post)
    return df


def combine(gens: pd.DataFrame, gens2: pd.DataFrame) -> pd.DataFrame:
    """Round 1 and round 2 in one table, with each row's id; round-2 rows that repeat round-1 text are dropped."""
    gens = gens.assign(round=1, id=gens.generator + ":" + gens.human_doc_id)
    if gens2 is None or gens2.empty:
        return gens
    gens2 = gens2.assign(
        round=2, id=gens2.generator + ":" + gens2.workflow + ":" + gens2.human_doc_id
    )
    both = pd.concat([gens, gens2], ignore_index=True)
    # A splice is mostly its human's text, so it can resemble a round-1 edit of that document: not a duplicate.
    dup = (
        gates.near_duplicates(both.text.tolist())
        & ((both["round"] == 2) & (both.workflow != "splice")).to_numpy()
    )
    both["drop"] = [
        d + ["duplicate"] if x and "duplicate" not in d else d
        for d, x in zip(both["drop"], dup)
    ]
    return both


def build(
    humans: pd.DataFrame | None = None,
    gens: pd.DataFrame | None = None,
    gens2: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict]:
    """(rows, stats). Rows hold both splits; `stats` records what was kept and dropped, and why."""
    if humans is None:
        humans = pd.read_parquet(workdocs.POOLS["train"] / "humans.parquet")
    if gens is None:
        gens = workdocs.load_generations("train")
        gens2 = round2.load() if gens2 is None else gens2
    gens = combine(gens, gens2)
    stats: dict = {}

    overlap = test_overlap(humans.text) >= OVERLAP_MIN
    stats["humans"] = {"pool": len(humans), "test_overlap": int(overlap.sum())}
    humans = humans[~overlap]
    h = humans.assign(
        id="human:" + humans.doc_id,
        label=0,
        generator="human",
        family="human",
        workflow="human",
        style=None,
        edit_type=None,
        change=np.nan,
        human_doc_id=humans.doc_id,
        round=0,
    )

    family = {g: c["family"] for g, c in workdocs.GENERATORS.items()}
    gens = gens.assign(family=gens.generator.map(family))
    leaked = gens.family.isin(TEST_ONLY_FAMILIES)
    if leaked.any():
        raise ValueError(
            f"test-only families in the training pool: {sorted(set(gens.generator[leaked]))}"
        )
    src = humans.set_index("doc_id")
    # Source dropped (test overlap) or no longer in the pool.
    orphan = ~gens.human_doc_id.isin(src.index)
    gens = gens.assign(
        drop=[
            d + (["no_source"] if o and "test_overlap" not in d else [])
            for d, o in zip(gens["drop"], orphan, strict=True)
        ]
    )
    stats["generations"] = {
        g: {
            "written": len(d),
            "kept": int(d["drop"].map(len).eq(0).sum()),
            "dropped": dict(Counter(r for rs in d["drop"] for r in rs).most_common()),
        }
        for g, d in gens.groupby("generator")
    }
    a = gens[gens["drop"].map(len) == 0]
    a = a.assign(
        label=1,
        split=a.human_doc_id.map(src["split"]),
        group=a.human_doc_id.map(src["group"]),
        kind=a.human_doc_id.map(src["kind"]),
    )
    for c in ("style", "edit_type"):
        if c not in a:
            a[c] = None
    # Generations from before styles existed are plain.
    a["style"] = a["style"].fillna("plain")

    rows = _normalize(pd.concat([h[COLUMNS[:-1]], a[COLUMNS[:-1]]], ignore_index=True))
    rows["n_words"] = rows.text.map(n_words)
    short = rows.n_words < MIN_WORDS
    stats["short_after_normalizing"] = {
        "human": int((short & (rows.label == 0)).sum()),
        "ai": int((short & (rows.label == 1)).sum()),
    }
    rows = rows[~short].sort_values("id", kind="stable").reset_index(drop=True)
    if rows.id.duplicated().any():
        raise ValueError("duplicate row ids")
    stats["rows"] = {
        s: {"human": int((d.label == 0).sum()), "ai": int((d.label == 1).sum())}
        for s, d in rows.groupby("split")
    }
    stats["by_generator"] = {
        s: d[d.label == 1].generator.value_counts().to_dict()
        for s, d in rows.groupby("split")
    }
    stats["by_kind"] = {
        k: {"human": int((d.label == 0).sum()), "ai": int((d.label == 1).sum())}
        for k, d in rows.groupby("kind")
    }
    stats["by_workflow"] = rows[rows.label == 1].workflow.value_counts().to_dict()
    stats["by_round"] = {
        str(k): int(v)
        for k, v in rows[rows.label == 1]["round"].value_counts().sort_index().items()
    }
    stats["by_style"] = rows[rows.label == 1]["style"].value_counts().to_dict()
    return rows, stats


def write(rows: pd.DataFrame, stats: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for s in ("train", "val"):
        rows[rows.split == s].reset_index(drop=True).to_parquet(OUT / f"{s}.parquet")
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")


def summary(stats: dict) -> str:
    lines = ["split   human     ai"]
    lines += [f"{s:<6}{v['human']:>7}{v['ai']:>7}" for s, v in stats["rows"].items()]
    lines += ["", "generator              written   kept   top drop reasons"]
    for g, v in stats["generations"].items():
        top = ", ".join(f"{r} {n}" for r, n in list(v["dropped"].items())[:3])
        lines.append(
            f"{g:<22}{v['written']:>8}{v['kept']:>7} ({100 * v['kept'] / v['written']:.0f}%)  {top}"
        )
    lines += [
        "",
        f"humans dropped for test overlap: {stats['humans']['test_overlap']} of {stats['humans']['pool']}",
    ]
    return "\n".join(lines)


def main() -> None:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    rows, stats = build()
    write(rows, stats)
    print(summary(stats))
    print(f"wrote {OUT}/train.parquet, val.parquet, stats.json")


if __name__ == "__main__":
    main()
