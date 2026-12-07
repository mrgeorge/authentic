import math
import re

import mlx.core as mx
import numpy as np
import pytest

from authentic.data.editspans import (
    ASSISTED,
    HUMAN,
    char_to_word,
    token_labels,
    word_labels,
)
from authentic.model import train

SOURCE = (
    "we met with the vendor on tuesday and agreed the rollout would start in march for the north region "
    "while the south region waits for the new billing system"
)


def test_identical_text_is_all_human_and_a_rewrite_is_all_assisted():
    assert (word_labels(SOURCE, SOURCE) == HUMAN).all()
    other = "an entirely different sentence about quarterly planning goals and hiring"
    assert (word_labels(SOURCE, other) == ASSISTED).all()


def test_only_changed_words_and_short_kept_runs_are_assisted():
    edited = SOURCE.replace("agreed the rollout", "confirmed that the rollout").replace(
        "waits for", "will wait until the launch of"
    )
    words = edited.split(" ")
    lab = word_labels(SOURCE, edited)
    assisted = {w for w, l in zip(words, lab) if l == ASSISTED}
    assert {"confirmed", "that", "will", "wait", "until", "launch", "of"} <= assisted
    # "the" between "until" and "launch" matches the source but is a 1-word run inside the rewrite
    assert lab[words.index("launch") - 1] == ASSISTED
    assert lab[words.index("vendor")] == HUMAN and lab[words.index("march")] == HUMAN


def test_case_and_punctuation_changes_are_not_edits():
    edited = SOURCE.replace("tuesday and", "Tuesday, and").replace("march", "March.")
    assert (word_labels(SOURCE, edited) == HUMAN).all()


def test_tokens_take_the_class_of_their_word():
    text = "kept words here rewritten bits"
    lab = np.array([HUMAN, HUMAN, HUMAN, ASSISTED, ASSISTED])
    # tokens with leading spaces, one word split in two, as the Qwen tokenizer does
    toks = [(m.start() - (m.start() > 0), m.end()) for m in re.finditer(r"\S+", text)]
    s, e = toks[3]
    toks[3:4] = [(s, s + 4), (s + 4, e)]
    assert token_labels(np.array(toks), text, lab).tolist() == [0, 0, 0, 1, 1, 1]
    assert char_to_word("ab cd")[[0, 2, 3]].tolist() == [0, 1, 1]


def _old_crop(text, rng, lo=100, hi=300, jitter=0.0):
    words = text.split(" ")
    n = int(rng.integers(lo, hi + 1))
    if jitter:
        n = min(n, math.ceil(len(words) * rng.uniform(1 - jitter, 1)))
    if len(words) <= n:
        return text
    start = int(rng.integers(0, len(words) - n + 1))
    return " ".join(words[start : start + n])


@pytest.mark.parametrize("n_words", [40, 150, 1000])
def test_crop_makes_the_same_draws_as_before(n_words):
    text = " ".join(f"w{i}" for i in range(n_words))
    a, b = np.random.default_rng(3), np.random.default_rng(3)
    for _ in range(50):
        assert train.crop(text, a, jitter=0.2) == _old_crop(text, b, jitter=0.2)


class _HF:
    def __call__(self, text, add_special_tokens, return_offsets_mapping):
        ms = list(re.finditer(r"\S+", text))
        return {
            "input_ids": [1 + len(m.group()) % 40 for m in ms],
            "offset_mapping": [(m.start() - (m.start() > 0), m.end()) for m in ms],
        }


class _Tok:
    _tokenizer = _HF()

    def encode(self, text):
        return self._tokenizer(text, False, True)["input_ids"]


def test_token_targets_use_word_labels_where_given():
    tok = _Tok()
    texts = ["a b c", "x y z w", "p q"]
    x, n = train.encode(tok, texts)
    labels = [None, np.array([0, 1, 1, 0]), None]
    got = train.token_targets(
        tok, texts, np.array([2, train.IGNORE, 0]), labels, np.array(n), x.shape[1]
    )
    I = train.IGNORE
    assert got.tolist() == [[2, 2, 2, I], [0, 1, 1, 0], [0, 0, I, I]]


def test_loss_is_the_same_for_per_row_and_broadcast_targets():
    rng = np.random.default_rng(0)
    logits = mx.array(rng.normal(size=(3, 5, train.N_CLASSES)).astype(np.float32))
    model = lambda *_: (mx.zeros(3), mx.zeros((3, 1)), logits)
    x, n = mx.zeros((3, 5), dtype=mx.int32), mx.array([5, 3, 4])
    label, inv, edited = (
        mx.array([1.0, 0, 1]),
        mx.array([1.0, 0, 0.4]),
        mx.array([0.0, 0, 1]),
    )
    cls = np.array([2, 0, train.IGNORE])
    per_row = train.loss_fn(model, x, n, label, inv, edited, mx.array(cls), 0.5, 0.5)[0]
    mat = train.token_targets(
        _Tok(), ["a b c d e", "a b c", "a b c d"], cls, [None] * 3, np.array(n), 5
    )
    per_tok = train.loss_fn(model, x, n, label, inv, edited, mx.array(mat), 0.5, 0.5)[0]
    assert per_row.item() == pytest.approx(per_tok.item(), abs=1e-6)


def test_splice_labels_mark_the_inserted_passage():
    from authentic.data.editspans import GENERATED, HUMAN, splice_labels

    source = "We opened the new office in May. It has room for forty people. Hiring starts next week."
    spliced = "We opened the new office in May. Staff will move in over the summer months. Hiring starts next week."
    lab = splice_labels(source, spliced)
    words = spliced.split(" ")
    inserted = {i for i, w in enumerate(words) if 7 <= i < 7 + 8}  # "Staff ... months."
    assert [w for i, w in enumerate(words) if lab[i] == GENERATED] == [
        words[i] for i in sorted(inserted)
    ]
    assert all(lab[i] == HUMAN for i in range(len(words)) if i not in inserted)


def test_splice_docs_label_the_passage_and_add_human_sources():
    import pandas as pd

    from authentic.eval.spans import evaluate, load_splice_docs

    src = "We opened the new office in May. It has room for forty people. Hiring starts next week."
    sp = "We opened the new office in May. Staff will move in over the summer months. Hiring starts next week."
    val = pd.DataFrame(
        {
            "id": ["human:a", "gemma4-26b:splice:a"],
            "text": [src, sp],
            "workflow": ["human", "splice"],
            "human_doc_id": ["a", "a"],
            "generator": ["human", "gemma4-26b"],
        }
    )
    docs = load_splice_docs(val).set_index("doc_id")
    d = docs.loc["gemma4-26b:splice:a"]
    ai = [d.text[a:b] for (a, b), y in zip(d.words, d.word_labels) if y]
    assert ai == ["Staff", "will", "move", "in", "over", "the", "summer", "months."]
    assert docs.loc["human:a", "ai_fraction"] == 0
    perfect = [y.astype(float) for y in docs.word_labels]
    m = evaluate(docs.reset_index(), perfect)
    assert m["within-doc AUROC"] == 1.0 and m["boundary F1@5"] == 1.0


def test_splice_crops_take_their_label_from_the_kept_words():
    import pandas as pd

    rows = pd.DataFrame(
        {
            "label": [1, 1, 1, 0],
            "workflow": ["splice", "splice", "polish", "human"],
            "change": [0.2, 0.2, 0.3, float("nan")],
        }
    )
    labels = [np.array([0, 0, 0, 0]), np.array([0, 2, 2, 0]), None, None]
    label, inv, edited, tok = train.follow_crop(
        train.doc_targets(rows), rows.workflow.to_numpy(), labels
    )
    assert label.tolist() == [0, 1, 1, 0]
    assert inv.tolist() == pytest.approx([0, 0.5, 0.3, 0])
    assert edited.tolist() == [0, 0, 1, 0]
    assert tok.tolist() == [train.IGNORE, train.IGNORE, train.IGNORE, 0]
