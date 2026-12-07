"""The example sets the viewer can show, in one shape, and each example's ground truth.

Every set becomes a frame with: id, text, label (1 = AI involved), workflow, kind, generator, n_words, length
(the calibration's word buckets), slice (test sets' truncations), source_id (the human text a polish or splice was
made from, when the set has it), plus the set's other columns for display.

True spans, in character offsets into the text as shown:
- human texts: none (all human);
- brief, notes, short and other fully generated texts: the whole text, AI-generated;
- splices: the words the diff against the human source doesn't keep (`editspans.splice_labels`), AI-generated;
- polished drafts: the words the diff rewrote (`editspans.word_labels`), AI-assisted. Training computes the same
  diff on normalized text; here it runs on the text as shown, so a word or two at an edge can differ;
- AITDNA: its character-level authorship (the "span" notion), words that are mostly the model's.
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import authentic

LENGTHS = ((0, "<75"), (75, "75-99"), (100, "100-149"), (150, "150-249"), (250, "250+"))
_WORD = re.compile(r"\S+")


def length_bucket(n: int) -> str:
    out = LENGTHS[0][1]
    for lo, name in LENGTHS:
        if n >= lo:
            out = name
    return out


@dataclass(frozen=True)
class SetInfo:
    name: str
    path: Path
    family: str  # "ours", "external" or "test"
    scores: str | None  # directory under runs/scores, or None
    description: str


def available() -> dict[str, SetInfo]:
    d = authentic.DATA_DIR
    sets = [
        SetInfo(
            "val", d / "train" / "val.parquet", "ours", "trainset", "our validation set"
        ),
        SetInfo(
            "train",
            d / "train" / "train.parquet",
            "ours",
            None,
            "our training set (score on demand)",
        ),
        SetInfo(
            "ext-val",
            d / "external" / "val.parquet",
            "external",
            None,
            "external validation (M4GT, MAGE)",
        ),
        SetInfo(
            "ext-train",
            d / "external" / "train.parquet",
            "external",
            None,
            "external training",
        ),
    ]
    for p in sorted((d / "eval").glob("*.parquet")):
        sets.append(SetInfo(p.stem, p, "test", p.stem, f"test set {p.stem}"))
    if (d / "gen" / "worktest2").is_dir():
        sets.append(
            SetInfo(
                "test-splice",
                d / "gen" / "worktest2",
                "test",
                None,
                "held-out test splices and their humans",
            )
        )
    return {s.name: s for s in sets if s.path.exists()}


def _ours(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    hum = df[(df.workflow == "human") & df.human_doc_id.notna()]
    src = hum.drop_duplicates("human_doc_id").set_index("human_doc_id").id
    has = df.workflow.isin(["polish", "splice"]) & df.human_doc_id.isin(src.index)
    df["source_id"] = None
    df.loc[has, "source_id"] = src.reindex(df.loc[has, "human_doc_id"]).to_numpy()
    df["slice"] = None
    return df


def _test(df: pd.DataFrame, name: str) -> pd.DataFrame:
    df = df.copy()
    if name in ("linkedin", "work_docs"):
        wf = df.decoding.where(df.label == 1, "human")
    elif name == "aitdna":
        wf = df.attack
    else:
        wf = np.where(
            df.label == 0,
            "human",
            np.where(df.attack != "none", df.attack, "generated"),
        )
    df["workflow"] = wf
    df["kind"] = df.domain
    df["slice"] = df.length_bucket
    # polished test drafts: the human source is the same document under the "human" generator, full length
    df["source_id"] = None
    pol = (df.workflow == "polish") & (df.label == 1)
    src = (
        df.doc_id[pol].str.replace(r"^(\w+):[^:]+:", r"\1:human:", regex=True) + "@full"
    )
    ok = src.isin(set(df.id))
    df.loc[src[ok].index, "source_id"] = src[ok].to_numpy()
    return df


def _test_splices() -> pd.DataFrame:
    from authentic.eval.spans import test_splice_frame

    df = test_splice_frame()
    df["label"] = (df.workflow == "splice").astype(int)
    df["kind"] = None
    df["source_id"] = np.where(
        df.workflow == "splice", "human:" + df.human_doc_id, None
    )
    df["slice"] = None
    return df


@functools.cache
def load(name: str) -> pd.DataFrame:
    info = available()[name]
    if name == "test-splice":
        df = _test_splices()
    else:
        df = pd.read_parquet(info.path)
        df = _test(df, name) if info.family == "test" else _ours(df)
    if "n_words" not in df:
        df["n_words"] = df.text.str.split().str.len()
    df["n_words"] = [len(t.split()) for t in df.text]  # as the server counts them
    df["length"] = [length_bucket(n) for n in df.n_words]
    for c in ("workflow", "kind", "generator", "slice"):
        df[c] = df[c].astype(object).where(df[c].notna(), None)
    df = df.drop_duplicates("id").reset_index(drop=True)
    return df


@functools.cache
def index(name: str) -> dict[str, int]:
    return {i: k for k, i in enumerate(load(name).id)}


def row(name: str, id_: str) -> pd.Series:
    return load(name).iloc[index(name)[id_]]


# ------------------------------------------------------------------------------------------------ truth


def _split_word_spans(text: str, labels: np.ndarray, cls: str) -> list[dict]:
    """Character spans of the `split(" ")` words whose label is set, merged into runs, trimmed of whitespace."""
    out: list[dict] = []
    pos, prev = 0, False
    for w, on in zip(text.split(" "), labels):
        a, b = pos, pos + len(w)
        pos = b + 1
        if not w.strip():
            continue  # an empty word (double space) neither starts nor breaks a run
        if not on:
            prev = False
            continue
        a += len(w) - len(w.lstrip())
        b -= len(w) - len(w.rstrip())
        if prev:
            out[-1]["end"] = b
        else:
            out.append({"start": a, "end": b, "cls": cls})
        prev = True
    return out


def _merge_char_labels(text: str, char: np.ndarray, cls: str) -> list[dict]:
    words = [(m.start(), m.end()) for m in _WORD.finditer(text)]
    out: list[dict] = []
    prev = -1
    for i, (a, b) in enumerate(words):
        if char[a:b].mean() > 0.5:
            if out and prev == i - 1:
                out[-1]["end"] = b
            else:
                out.append({"start": a, "end": b, "cls": cls})
            prev = i
    return out


@functools.cache
def _aitdna_chars() -> dict[str, tuple[str, np.ndarray]]:
    raw = pd.read_parquet(
        authentic.RAW_DIR / "aitdna" / "span" / "test-00000-of-00001.parquet"
    )
    out = {}
    for i, r in raw.iterrows():
        segs = list(r["data"])
        text = "".join(s["text"] for s in segs)
        char = np.concatenate(
            [np.full(len(s["text"]), s["author"] == "Bot", dtype=bool) for s in segs]
        )
        out[f"aitdna:{i}"] = (text, char)
    return out


def truth(name: str, r: pd.Series) -> dict:
    """The example's ground truth: document label, how it was made, and the true AI spans where known."""
    from authentic.data.editspans import ASSISTED, GENERATED, splice_labels, word_labels

    text, label, wf = r.text, int(r.label), r.workflow
    out = {
        "label": label,
        "workflow": wf,
        "generator": r.generator,
        "spans": [],
        "spans_from": None,
    }
    src = r.get("source_id")
    if label == 0:
        out["spans_from"] = "human text: no AI spans"
    elif wf == "splice" and src:
        lab = splice_labels(row(name, src).text, text) == GENERATED
        out["spans"] = _split_word_spans(text, lab, "ai_generated")
        out["spans_from"] = "diff against the human source (splice)"
    elif wf == "polish" and src:
        lab = word_labels(row(name, src).text, text) == ASSISTED
        out["spans"] = _split_word_spans(text, lab, "ai_assisted")
        out["spans_from"] = "diff against the human source (polish)"
    elif name == "aitdna":
        full = _aitdna_chars().get(str(r.doc_id))
        if full and full[0].startswith(text):
            out["spans"] = _merge_char_labels(
                text, full[1][: len(text)], "ai_generated"
            )
            out["spans_from"] = "AITDNA character authorship (span notion)"
        else:
            out["spans_from"] = "AITDNA authorship doesn't line up with this slice"
    elif wf in ("polish", "splice"):
        out["spans_from"] = "human source not in this set: spans unknown"
    elif name in ("wild_2026",):
        out["spans_from"] = "label is Pangram's, not ground truth"
    else:
        words = [(m.start(), m.end()) for m in _WORD.finditer(text)]
        if words:
            out["spans"] = [
                {"start": words[0][0], "end": words[-1][1], "cls": "ai_generated"}
            ]
        out["spans_from"] = "fully generated"
    if out["spans"]:
        n = sum(1 for _ in _WORD.finditer(text))
        covered = sum(
            len(_WORD.findall(text[s["start"] : s["end"]])) for s in out["spans"]
        )
        out["ai_share"] = round(covered / max(n, 1), 3)
    elif label == 0:
        out["ai_share"] = 0.0
    return out
