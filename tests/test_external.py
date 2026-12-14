import numpy as np
import pandas as pd
import pytest

from authentic.data import external as X

HUMAN = " ".join(f"word{i}" for i in range(60))


def test_cut_removes_exactly_the_repeated_prompt():
    prompt = " ".join(HUMAN.split()[:30])
    ai = f"{prompt} and then the model wrote this."
    originals = {tuple(X.words(HUMAN)[: X.KEY_WORDS]): [(X.words(HUMAN), "g")]}
    k, group = X.repeated_prompt(ai, originals)
    assert (k, group) == (30, "g")
    assert X.cut(ai, k) == "and then the model wrote this."
    assert X.cut("one two, three four", 2) == "three four"
    assert X.cut("one two", 2) == ""
    assert X.repeated_prompt("something else entirely " * 5, originals) is None


def test_openai_and_unknown_models_cant_get_in():
    assert not any(X.keep_model(m) for m in X.OPENAI)
    assert X.keep_model("mixtral-8x7b")
    with pytest.raises(ValueError):
        X.keep_model("gpt-9")


def test_lengths_and_sources_match_across_labels():
    rng = np.random.default_rng(0)
    d = pd.DataFrame(
        {
            "source": rng.choice(["a", "b"], 4000),
            "label": [0] * 2000 + [1] * 2000,
            "n_words": np.r_[rng.integers(50, 400, 2000), rng.integers(50, 200, 2000)],
            "generator": ["human"] * 2000 + list(rng.choice(["m", "n"], 2000)),
        }
    )
    out = X.match_lengths(d, 500, rng)
    assert (out.label == 0).sum() == (out.label == 1).sum() == 500
    ct = pd.crosstab([out.source, out["bin"]], out.label)
    assert (ct[0] == ct[1]).all()


def test_split_keeps_held_out_pipelines_and_originals_apart():
    d = pd.DataFrame(
        {
            "source": ["mage:xsum", "mage:xsum", "mage:cmv", "m4gt:arxiv"],
            "generator": ["human", "7B", "7B", "cohere"],
            "label": [0, 1, 1, 1],
            "workflow": ["human", "continuation", "continuation", "prompted"],
            "group": ["00000000aa", "00000000aa", "ffffffffbb", "ffffffffcc"],
        }
    )
    assert X.assign_split(d).tolist() == ["val", "unused", "val", "val"]
