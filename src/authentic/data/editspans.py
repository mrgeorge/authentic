"""Word labels for polished drafts and splices, from a word diff against their human source.

Both texts are compared after the same normalization the model sees (canon-2 and, for training, `training_view`),
word by word on letters and digits only, so case, punctuation and quote changes don't count as edits.

- A word of the polished text inside an unchanged run of at least `MIN_RUN` words is human (class 0): the person
  wrote it and the model kept it.
- Every other word is AI-assisted (class 1): the model rewrote, inserted or moved it. Short unchanged runs inside a
  rewrite (a kept "the", "and we") are counted with the rewrite, since keeping a common word is not evidence the
  person wrote that stretch.

Words are the `text.split(" ")` words that `authentic.model.train.crop` works with.
"""

from __future__ import annotations

import difflib
import re

import numpy as np

HUMAN, ASSISTED, GENERATED = 0, 1, 2
MIN_RUN = 3
_NON_WORD = re.compile(r"\W+")


def key(word: str) -> str:
    return _NON_WORD.sub("", word.lower())


def splice_labels(source: str, spliced: str, min_run: int = MIN_RUN) -> np.ndarray:
    """Class per word of a splice (round 2): HUMAN where it keeps a run of `source`, GENERATED elsewhere.

    The model wrote the inserted passage without seeing what it replaced, so the diff recovers the passage; a
    passage word that repeats a 3-word run of the document would count as human, which the splice gates make rare.
    """
    return np.where(
        word_labels(source, spliced, min_run) == ASSISTED, GENERATED, HUMAN
    ).astype(np.int8)


def word_labels(source: str, edited: str, min_run: int = MIN_RUN) -> np.ndarray:
    """Class per word of `edited`: HUMAN where it keeps a run of `source`, else ASSISTED."""
    a = [key(w) for w in source.split(" ")]
    b = [key(w) for w in edited.split(" ")]
    labels = np.full(len(b), ASSISTED, dtype=np.int8)
    for op, _, _, j1, j2 in difflib.SequenceMatcher(
        None, a, b, autojunk=False
    ).get_opcodes():
        if op == "equal" and j2 - j1 >= min_run:
            labels[j1:j2] = HUMAN
    return labels


def char_to_word(text: str) -> np.ndarray:
    """For each character of `text`, the index of its `split(" ")` word; a space belongs to the next word."""
    out = np.cumsum([c == " " for c in text], dtype=np.int64)
    return out


def token_labels(offsets: np.ndarray, text: str, labels: np.ndarray) -> np.ndarray:
    """Class per token from word classes. A token takes the word of its first non-space character."""
    if len(offsets) == 0:
        return np.zeros(0, dtype=np.int64)
    words = char_to_word(text)
    out = np.empty(len(offsets), dtype=np.int64)
    for i, (s, e) in enumerate(offsets):
        c = s
        while c < e - 1 and text[c] == " ":
            c += 1
        out[i] = labels[min(words[min(c, len(text) - 1)], len(labels) - 1)]
    return out
