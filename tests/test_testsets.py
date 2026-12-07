import pandas as pd

from authentic.eval.testsets import n_words, truncate_words, with_length_buckets


def test_truncate_preserves_whitespace():
    t = "Hook line.\n\nSecond   para has words.\nThird"
    assert truncate_words(t, 2) == "Hook line."
    assert truncate_words(t, 4) == "Hook line.\n\nSecond   para"
    assert truncate_words(t, 100) == t
    assert n_words(truncate_words(t, 5)) == 5


def test_length_buckets_only_for_long_enough_docs():
    docs = pd.DataFrame(
        {
            "doc_id": ["a", "b"],
            "text": [" ".join(["w"] * 60), " ".join(["w"] * 120)],
            "label": [0, 1],
        }
    )
    out = with_length_buckets(docs, buckets=(50, 100))
    assert sorted(out["id"]) == ["a@50", "a@full", "b@100", "b@50", "b@full"]
    assert (out.loc[out.length_bucket == "50", "n_words"] == 50).all()
