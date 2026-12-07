import re

import numpy as np
import pytest
from mlx import nn

from authentic.data.canonical import canonical2
from authentic.eval import spans
from authentic.model import train


class _Text(nn.Module):
    """Shaped like mlx_lm's Qwen3.5 text model: embeddings, no decoder layers, a final norm."""

    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(50, 8)
        self.layers = []
        self.norm = nn.Identity()


class _Lang(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _Text()


class _LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = _Lang()


class _HF:
    """Word-level stand-in for a Hugging Face tokenizer with offsets."""

    def __call__(self, text, add_special_tokens, return_offsets_mapping):
        assert not add_special_tokens and return_offsets_mapping
        ms = list(re.finditer(r"\S+", text))
        return {
            "input_ids": [1 + len(m.group()) % 40 for m in ms],
            "offset_mapping": [(m.start(), m.end()) for m in ms],
        }


class _Tok:
    _tokenizer = _HF()

    def encode(self, text):
        return self._tokenizer(text, False, True)["input_ids"]


@pytest.mark.parametrize("n", [1, 300, 512, 513, 1000, 2048])
def test_windows_cover_every_token_and_end_flush(n):
    w = train.windows(n)
    assert w[0][0] == 0 and w[-1][1] == n
    assert all(e - s == min(n, train.MAX_TOKENS) for s, e in w)
    covered = np.zeros(n, bool)
    for s, e in w:
        covered[s:e] = True
    assert covered.all()


def test_long_texts_are_read_in_windows_and_averaged():
    model = train.Detector(_LM(), 8, token_hidden=4)
    tok = _Tok()
    words = [("a" * (1 + i % 9)) for i in range(1100)]
    probs, offsets = train.predict_tokens(model, tok, " ".join(words))
    assert probs.shape == (1100, train.N_CLASSES) and offsets.shape == (1100, 2)
    assert np.allclose(probs.sum(1), 1, atol=1e-5)
    # The stand-in backbone has no context, so a token's probabilities can't depend on its window.
    short, _ = train.predict_tokens(model, tok, " ".join(words[:9]))
    for i in range(9):
        assert np.allclose(probs[i::9], short[i], atol=1e-5)
    empty, off = train.predict_tokens(model, tok, "")
    assert empty.shape == (0, train.N_CLASSES) and off.shape == (0, 2)


def _raw_words(text):
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def test_alignment_maps_normalized_words_back_to_raw_words():
    raw = "Intro —  Birds sing.\n\n1. “Robins” don't fly - at night; THEY rest."
    words = _raw_words(raw)
    text, norm, to_raw = spans.align_words(raw, words, canonical2)
    assert text == canonical2(raw)
    for (s, e), i in zip(norm, to_raw):
        assert spans._key(text[s:e]) == spans._key(canonical2(raw[slice(*words[i])]))
    unmapped = {
        raw[slice(*words[i])] for i in set(range(len(words))) - set(to_raw.tolist())
    }
    assert unmapped == {"—", "1.", "-"}


def test_word_scores_follow_the_tokens_of_each_word():
    raw = "Human words here — then AI words."
    docs = spans.pd.DataFrame(
        {"doc_id": ["d"], "text": [raw], "words": [_raw_words(raw)]}
    )
    text = canonical2(raw)
    toks = _raw_words(text)
    p_human = np.array([0.9, 0.9, 0.9, 0.2, 0.2, 0.2])
    assert len(toks) == len(p_human)
    probs = np.stack([p_human, 1 - p_human, np.zeros_like(p_human)], axis=1)
    stats = {
        "d": {
            "text": text,
            "probs": probs,
            "start": np.array([a for a, _ in toks]),
            "end": np.array([b for _, b in toks]),
        }
    }
    (got,) = spans.v1_word_scores(docs, stats, canonical2)
    assert np.isnan(got[3])  # the dash
    assert np.allclose(np.delete(got, 3), [0.1, 0.1, 0.1, 0.8, 0.8, 0.8])
    with pytest.raises(AssertionError):
        spans.v1_word_scores(docs, stats, lambda t: t)


def test_windowed_scores_match_first_512_on_short_texts_and_take_the_max_on_long():
    model = train.Detector(_LM(), 8, token_hidden=4, involvement="two-part")
    tok = _Tok()
    short = [" ".join(["ab"] * 10), " ".join(["abc"] * 300)]
    long_ = " ".join(("a" * (1 + i % 7)) for i in range(1300))
    got = train.predict_windowed(model, tok, short + [long_])
    ref = train.predict_heads(model, tok, short)
    for k in ref:
        assert got[k][:2] == pytest.approx(ref[k], abs=1e-5), k
    ids = long_.split()
    per = [
        train.predict_heads(model, tok, [" ".join(ids[s:e])])
        for s, e in train.windows(len(ids))
    ]
    assert got["p_ai"][2] == pytest.approx(max(p["p_ai"][0] for p in per), abs=1e-5)
    assert got["involvement"][2] == pytest.approx(
        np.mean([p["involvement"][0] for p in per]), abs=1e-5
    )
