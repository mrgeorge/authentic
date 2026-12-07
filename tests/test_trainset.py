import numpy as np
import pandas as pd
import pytest

from authentic.data import trainset

WORDS = " ".join(f"word{i}" for i in range(120))


def _humans():
    return pd.DataFrame(
        {
            "doc_id": ["enron:1", "wild:a", "wild:b", "wild:leak"],
            "text": [
                "Hi team,\nthe report is late.\n" + WORDS + "\nThanks,\nKen",
                WORDS,
                WORDS + " extra",
                WORDS + " leak",
            ],
            "kind": ["work email", "product page", "product page", "product page"],
            "group": ["enron:1", "a.com", "b.com", "c.com"],
            "split": ["train", "val", "train", "train"],
        }
    )


def _gens(generators=("gemma4-26b", "claude-haiku-5-5", "gemma4-26b", "gemma4-26b")):
    return pd.DataFrame(
        {
            "human_doc_id": ["enron:1", "wild:a", "wild:b", "wild:leak"],
            "generator": list(generators),
            "workflow": ["brief", "polish", "notes", "brief"],
            "text": [
                "Subject: Late report\n\n" + WORDS + "\n\nBest,\nKen",
                "Subject: New pages\n\n" + WORDS,
                "x " * 20,
                WORDS,
            ],
            "drop": [[], [], ["empty"], ["test_overlap"]],
            "change": [np.nan, 0.3, np.nan, np.nan],
            "style": ["plain", "humanizer", None, None],
            "edit_type": [None, "tone", None, None],
        }
    )


@pytest.fixture
def no_overlap(monkeypatch):
    monkeypatch.setattr(
        trainset,
        "test_overlap",
        lambda texts: np.array([5 if t.endswith("leak") else 0 for t in texts]),
    )


def test_build_labels_splits_and_drops(no_overlap):
    rows, stats = trainset.build(_humans(), _gens())
    assert stats["humans"]["test_overlap"] == 1
    assert "human:wild:leak" not in set(rows.id)
    ai = rows[rows.label == 1].set_index("id")
    # Kept generations take their source's split and group; gated ones are gone.
    assert set(ai.index) == {"gemma4-26b:enron:1", "claude-haiku-5-5:wild:a"}
    assert ai.loc["claude-haiku-5-5:wild:a", "split"] == "val"
    assert ai.loc["claude-haiku-5-5:wild:a", "group"] == "a.com"
    assert ai.loc["gemma4-26b:enron:1", "family"] == "gemma"
    # Emails are normalized on both sides: no subject line, no sign-off, one paragraph.
    for t in rows[rows.kind == "work email"].text:
        assert "Subject" not in t and "\n" not in t
    # A leading subject line goes on every kind: no human web page has one.
    assert not ai.loc["claude-haiku-5-5:wild:a", "text"].startswith("Subject")
    assert stats["generations"]["gemma4-26b"] == {
        "written": 3,
        "kept": 1,
        "dropped": {"empty": 1, "test_overlap": 1},
    }
    assert stats["rows"] == {
        "train": {"human": 2, "ai": 1},
        "val": {"human": 1, "ai": 1},
    }


def test_build_rejects_held_out_family(no_overlap):
    with pytest.raises(ValueError, match="test-only"):
        trainset.build(
            _humans(), _gens(("gpt-5.5", "gemma4-26b", "gemma4-26b", "gemma4-26b"))
        )


def test_round2_rows_carry_the_workflow(no_overlap):
    g2 = pd.DataFrame(
        {
            "human_doc_id": ["wild:b", "enron:1", "wild:a"],
            "generator": ["gemini-3.6-flash", "gemma4-26b", "claude-haiku-5-5"],
            "workflow": ["splice", "short", "polish"],
            "text": [
                WORDS + " plus a new passage",
                " ".join(f"post{i}" for i in range(90)),
                "Subject: New pages\n\n" + WORDS,
            ],
            "drop": [[], [], []],
            "change": [0.1, np.nan, 0.3],
            "style": ["plain", "terse", "plain"],
            "edit_type": [None, None, "tone"],
        }
    )
    rows, stats = trainset.build(_humans(), _gens(), g2)
    ai = rows[rows.label == 1].set_index("id")
    assert ai.loc["gemini-3.6-flash:splice:wild:b", "round"] == 2
    assert ai.loc["gemini-3.6-flash:splice:wild:b", "split"] == "train"
    assert ai.loc["gemma4-26b:enron:1", "round"] == 1
    # Round 1 and round 2 can share a human; the round-2 row is kept unless it repeats round-1 text.
    assert "gemma4-26b:short:enron:1" in ai.index
    assert (
        "claude-haiku-5-5:polish:wild:a" not in ai.index
    )  # same text as round 1's polish of wild:a
    assert stats["by_round"] == {"1": 2, "2": 2}
