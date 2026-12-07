from authentic.data import round2 as r

DOC = (
    "PORT WASHINGTON, N.Y. (SEPT. 1, 2022) Dr. Lee joined the team today. She leads the clinical group. "
    "Her work covers wound care and training. She has spoken at many events. The team grew last year. "
    "Sales rose by a third. Customers asked for more support. We hired four people. "
    "More news will follow soon."
)


def test_sentences_skip_abbreviations():
    s = [DOC[a:b] for a, b in r.sentences(DOC)]
    assert s[0].startswith("PORT WASHINGTON") and s[0].endswith(
        "joined the team today."
    )
    assert s[1] == "She leads the clinical group."
    assert s[-1] == "More news will follow soon."
    assert len(s) == 9


def test_plan_is_stable_and_on_boundaries():
    starts = {a for a, _ in r.sentences(DOC)}
    ends = {b for _, b in r.sentences(DOC)}
    for i in range(30):
        p = r.plan_splice(DOC, f"splice:d{i}")
        assert p == r.plan_splice(DOC, f"splice:d{i}")
        assert p["start"] in starts and p["start"] > 0
        if p["mode"] == "replace":
            assert p["end"] in ends and p["end"] < len(DOC.rstrip())
        elif p["mode"] == "insert":
            assert p["end"] == p["start"]
        else:
            assert p["end"] == len(DOC)
        assert p["words"] > 0


def test_prompt_hides_replaced_text():
    for i in range(30):
        p = r.plan_splice(DOC, f"splice:d{i}")
        prompt = r.splice_prompt("blog post", DOC, p)
        if p["mode"] == "replace":
            assert DOC[p["start"] : p["end"]] not in prompt and r.MARK in prompt
        if p["mode"] == "continue":
            assert DOC[p["start"] :].strip() not in prompt and r.MARK not in prompt


def test_assemble_offsets():
    for i in range(30):
        p = r.plan_splice(DOC, f"splice:d{i}")
        text, a, b = r.assemble(DOC, p, "  A new\npassage.  ")
        assert text[a:b] == "A new passage."
        assert text[:a].strip() == DOC[: p["start"]].strip()
        assert text[b:].strip() == DOC[p["end"] :].strip()


def test_too_short():
    assert r.plan_splice("One. Two. Three.", "splice:x") is None


def test_splice_gates():
    p = {"mode": "replace", "start": 0, "end": 0, "words": 20}
    good = "The team also opened a second office in Denver, which now handles support for customers in the west."
    assert r.splice_reasons({"passage": good, "splice": p}, DOC) == []
    assert "format" in r.splice_reasons(
        {"passage": good + " [YOUR TEXT HERE]", "splice": p}, DOC
    )
    assert "length" in r.splice_reasons({"passage": good * 5, "splice": p}, DOC)
    copied = "Her work covers wound care and training. She has spoken at many events."
    assert "copy" in r.splice_reasons({"passage": copied, "splice": p}, DOC)
    assert "new_email" in r.splice_reasons(
        {"passage": good + " Write to a@b.com.", "splice": p}, DOC
    )


def test_test_splices_stay_out_of_training(tmp_path, monkeypatch):
    # Test splices write to their own directory, which `load()` (training) never reads.
    assert r.OUT_TEST != r.OUT
    from authentic.data import workdocs

    assert not set(r.TEST_VOLUME) & set(workdocs.TRAIN_GENERATORS)
