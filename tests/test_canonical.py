import numpy as np

from authentic.data.canonical import canonical, canonical2, training_view
from authentic.eval import shortcuts

BODY = " ".join(f"word{i}" for i in range(30))


def test_breaks_between_sentences_are_invisible():
    one = f"We shipped it. {BODY}. Thanks for reading."
    variants = [
        one.replace(". ", ".\n"),
        one.replace(". ", ".\n\n"),
        one.replace(". ", ".  \t"),
        "- " + one.replace(". ", ".\n- "),
    ]
    assert {canonical(v) for v in variants} == {canonical(one)}


def test_titles_go_and_sentences_stay():
    body = f"we shipped it. {BODY}"
    assert canonical(f"Release Notes: March\n\n{body}.") == body
    assert canonical(f"# Plan\nQ3 rollout\n{body}") == body
    assert canonical(f"We shipped it.\n{BODY}") == body
    # Too little would be left: the first line isn't a title.
    assert (
        canonical("Short first line\nand a few words")
        == "short first line and a few words"
    )


def test_typography_folds():
    fancy = "It\u2019s \u201cdone\u201d \u2014 really , see pages 3\u20134\u2026"
    plain = 'it\'s "done" - really, see pages 3-4'
    assert canonical(fancy) == canonical(plain)


def test_markup_and_pictographs_go():
    marked = "Use `kubectl` and *never* 'force' it [2]_ \U0001f680"
    assert canonical(marked) == "use kubectl and never force it"
    assert canonical("It's the team's plan") == "it's the team's plan"


def test_canonical_is_stable():
    for t in (
        f"Title\n\n{BODY}.",
        "It\u2019s done \u2014 really \u2026",
        "a -- b . C",
        "x.Yes it is!",
    ):
        once = canonical(t)
        assert canonical(once) == once


def test_layout_probe_finds_a_planted_tell_and_canonical_removes_it():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    texts = [f"{BODY}.{chr(10) * (1 + int(label))}{BODY}." for label in y]
    assert shortcuts.probe(texts, y, texts, y, shortcuts.layout)[0] > 0.99
    clean = [canonical(t) for t in texts]
    assert shortcuts.probe(clean, y, clean, y, shortcuts.layout)[0] < 0.6


def test_audit_sees_normalization_that_reads_layout():
    # canon-1's known leak: it drops a title only when the title has a line to itself.
    texts = [f"{BODY}.", f"Release notes\n\n{BODY}."]
    assert shortcuts.layout_sensitivity(texts, [0, 1], canonical) == {0: 0.0, 1: 1.0}
    flat = lambda t: canonical(" ".join(t.split()))
    assert shortcuts.layout_sensitivity(texts, [0, 1], flat) == {0: 0.0, 1: 0.0}


def test_canon2_cannot_read_layout():
    rng = np.random.default_rng(0)
    pieces = [
        "Release Notes",
        "-",
        "1.",
        "We shipped it.",
        "##",
        "\u2022",
        "really \u2014 fast",
        "do n't",
        "a--b",
        BODY,
    ]
    spaces = ["\n", "\n\n", " ", "\t", "\r\n", "\u00a0"]
    for _ in range(500):
        picked = [str(p) for p in rng.choice(pieces, 8)]
        one = " ".join(picked)
        spread = "".join(p + str(rng.choice(spaces)) for p in picked)
        assert canonical2(spread) == canonical2(one)
    texts = [f"{BODY}.", f"Release notes\n\n- {BODY}."]
    assert shortcuts.layout_sensitivity(texts, [0, 1], canonical2) == {0: 0.0, 1: 0.0}


def test_canon2_folds_markers_dashes_and_tokenization():
    listed = "Plans:\n- ship it\n2. test it"
    assert canonical2(listed) == canonical2("Plans: ship it test it")
    assert (
        canonical2("fast \u2014 really fast")
        == canonical2("fast - really fast")
        == "fast really fast"
    )
    assert (
        canonical2("they do n't , the company 's team")
        == "they don't, the company's team"
    )
    assert canonical2("pages 3\u20134") == "pages 3-4"


def test_training_view_drops_titles():
    assert canonical2(training_view(f"Release Notes\n\n{BODY}.")) == BODY


def test_homoglyph_attack_is_folded_back_to_latin():
    from authentic.data.canonical import canonical2, canonical3

    clean = "The committee approved the new policy on Tuesday, and the rollout begins next month."
    attacked = clean.translate(
        str.maketrans("aeopcxyiTA", "аеорсхуіТΑ")
    )  # Cyrillic and Greek look-alikes
    assert attacked != clean
    assert canonical3(attacked) == canonical2(clean)


def test_text_without_the_attack_is_left_as_canon2():
    from authentic.data.canonical import canonical2, canonical3

    for text in (
        "We measure Fe Kα lines and the Jc(B) curve at 4 K.",  # physics notation mixes scripts in one word
        "Привет, это обычный текст. And this sentence is English.",  # genuine Cyrillic stays Cyrillic
        "Plain English with no other scripts at all.",
    ):
        assert canonical3(text) == canonical2(text)


def test_genuine_cyrillic_words_survive_inside_an_attacked_text():
    from authentic.data.canonical import fold_lookalikes

    attacked = " ".join(["wоrd"] * 10 + ["привет"])
    out = fold_lookalikes(attacked)
    assert "word" in out and "привет" in out
