import numpy as np
import pandas as pd

from authentic.data.mirrors import _final_text, is_prose
from authentic.eval.spans import _tokens_to_words, _window_mean, evaluate


def test_window_mean_ignores_nan():
    x = np.array([np.nan, 1.0, 3.0, np.nan, 5.0])
    out = _window_mean(x, 3)
    assert np.allclose(out, [1.0, 2.0, 2.0, 4.0, 5.0])


def test_tokens_to_words_averages_overlapping_tokens():
    # "ab cd": tokens "a"(0,1) "b"(1,2) " c"(2,4) "d"(4,5)
    tok = np.array([1.0, 3.0, 10.0, 20.0])
    start, end = np.array([0, 1, 2, 4]), np.array([1, 2, 4, 5])
    words = [(0, 2), (3, 5)]
    assert np.allclose(_tokens_to_words(tok, start, end, words), [2.0, 15.0])


def test_evaluate_perfect_scores():
    labs = [np.array([0, 0, 1, 1, 0], bool), np.array([0, 0, 0, 0], bool)]
    docs = pd.DataFrame({"word_labels": labs, "ai_fraction": [0.4, 0.0]})
    m = evaluate(docs, [lab.astype(float) for lab in labs])
    assert m["word AUROC"] == 1.0 and m["within-doc AUROC"] == 1.0
    assert m["boundary F1@5"] == 1.0 and m["span F1"] == 1.0


def test_final_text_strips_harmony_and_quotes():
    raw = '<|channel|>analysis<|message|>think<|end|><|start|>assistant<|channel|>final<|message|>"Hi there."<|return|>'
    assert _final_text(raw) == "Hi there."


def test_is_prose():
    assert is_prose(
        "I loved this hotel. The staff were kind and the room was clean. " * 3
    )
    assert not is_prose("From: a@b.c\nDate: today\n> quoted reply\nok")


def test_strip_markdown():
    from authentic.data.mirrors import strip_markdown

    assert (
        strip_markdown("## Title\nI **love** this *so* much, 2*3*4")
        == "Title\nI love this so much, 2*3*4"
    )


def test_final_text_strips_gemma_thinking():
    assert (
        _final_text("<|channel>thought\nplan...<channel|>Great coffee here.<turn|>")
        == "Great coffee here."
    )
