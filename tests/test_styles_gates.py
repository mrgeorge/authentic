from collections import Counter
from types import SimpleNamespace

import numpy as np

from authentic.data import gates, splits, styles, workdocs


def test_edit_phrasings_are_disjoint_across_splits():
    by = Counter((p["type"], p["split"]) for p in styles.EDIT_PROMPTS)
    for t in styles.EDIT_TYPES:
        assert (by[(t, "train")], by[(t, "val")], by[(t, "test")]) == (4, 1, 1)
    texts = [p["text"] for p in styles.EDIT_PROMPTS]
    assert len(set(texts)) == len(texts)


def test_pick_edit_uses_the_documents_split_and_is_stable():
    for i in range(50):
        e = styles.pick_edit(f"doc{i}", "val")
        assert e["split"] == "val" and e == styles.pick_edit(f"doc{i}", "val")
    types = Counter(styles.pick_edit(f"d{i}", "train")["type"] for i in range(2000))
    assert set(types) == set(styles.EDIT_TYPES) and min(types.values()) > 120


def test_style_shares():
    c = Counter(styles.pick_style(f"d{i}")[0] for i in range(4000))
    assert (
        0.5 < c["plain"] / 4000 < 0.7
        and c["humanizer"] > c["persona_busy"] > c["persona_casual"] > 0
    )


def test_train_prompt_for_polish_and_brief():
    h = SimpleNamespace(
        doc_id="x1",
        workflow="polish",
        split="train",
        kind="work email",
        n_words=120,
        text="Original text.",
    )
    prompt, meta = workdocs.train_prompt(h, None, np.random.default_rng(0))
    assert "Original text." in prompt and "work email" in prompt
    assert meta["edit_type"] in styles.EDIT_TYPES and meta["style"]
    brief = {
        "audience": "the team",
        "topic": "Q3.",
        "key_points": ["up 5%"],
        "tone": "plain",
        "notes": "q3",
    }
    h2 = SimpleNamespace(**{**h.__dict__, "workflow": "brief"})
    prompt2, meta2 = workdocs.train_prompt(h2, brief, np.random.default_rng(0))
    assert "Points to cover" in prompt2 and "edit_type" not in meta2


def test_clean_strips_chat_framing_but_keeps_content():
    raw = (
        "Here’s a polished version of your email:\n\n---\n\nHi Sam,\n\nThe launch moved to May.\n\n"
        "Best,\n[Your Name]\n\n---\n\nWould you like me to adjust the tone further?"
    )
    assert gates.clean(raw) == "Hi Sam,\n\nThe launch moved to May.\n\nBest,"
    human_like = (
        "Hi Sam,\n\nWe have two seats left.\n\nLet me know if you’re interested!"
    )
    assert gates.clean(human_like) == human_like
    notes = "The text.\n\n**Key changes:**\n- tightened"
    assert gates.clean(notes) == "The text."


HUMAN = " ".join(f"word{i}" for i in range(100))


def test_reasons():
    assert gates.reasons("too short", HUMAN, "brief") == ["empty"]
    assert gates.reasons(HUMAN, HUMAN, "polish") == ["unchanged"]
    assert "copy" in gates.reasons(HUMAN + " extra", HUMAN, "notes")
    other = " ".join(f"other{i}" for i in range(100))
    assert gates.reasons(other, HUMAN, "brief") == []
    assert gates.reasons(
        other + " " + other + " " + other + " " + other, HUMAN, "brief"
    ) == ["length"]
    assert "refusal" in gates.reasons(
        "I can't help with that request. " + other, HUMAN, "brief"
    )
    assert "placeholder" in gates.reasons(other + " [Company Name]", HUMAN, "brief")
    assert "placeholder" not in gates.reasons(
        other + " [Company Name]", HUMAN + " [Company Name]", "polish"
    )


def test_near_duplicates():
    a = " ".join(f"w{i}" for i in range(200))
    b = a + " one more"
    c = " ".join(f"z{i}" for i in range(200))
    assert gates.near_duplicates([a, c, b]).tolist() == [False, False, True]


def test_test_overlap_counts_shared_13_word_runs(monkeypatch):
    test_text = " ".join(f"t{i}" for i in range(40))
    monkeypatch.setattr(splits, "_test_grams", lambda: splits.gram_hashes(test_text))
    reused = "intro words " + " ".join(f"t{i}" for i in range(14)) + " outro"
    fresh = " ".join(f"f{i}" for i in range(40))
    assert splits.test_overlap([reused, fresh]).tolist() == [2, 0]
