"""Span-level evaluation on AITDNA: which words of a co-written document did the model write?

    uv run python -m authentic.eval.spans            # score span baselines (cached) and print metrics

Gold labels come from AITDNA's "span" authorship notion: every character of the final document is
attributed to the user or the model. We score at the word level (a word is AI if most of its characters
are), because many AI spans are autocomplete fragments of a few characters.

Metrics (per method):
- word AUROC           threshold-free ranking of AI vs human words, pooled across documents
- span F1              word-level F1 of AI predictions at a threshold calibrated on human-only documents
                       (5% of their words flagged), so nothing is tuned on the answers
- within-doc AUROC     AUROC computed inside each mixed document, then averaged: pure localization, since
                       anything that only knows *which documents* are AI-heavy scores 0.5 here
- boundary F1@5        F1 of predicted vs gold AI/human boundaries, counting a match within 5 words
- fraction MAE         mean absolute error of the predicted AI share of each document
- fraction Spearman    rank correlation of predicted vs gold AI share across documents

Methods:
- `doc broadcast`      a document-level detector's score copied to every word (no localization)
- `zs ... /window`     per-token zero-shot statistics averaged over a centred window of tokens
- `desklib/window`     the desklib classifier run on a sliding window of words around each position
- `authentic-<run>/token head`  a trained v1 run's token head, P(not human) per token, read in 512-token
                       windows on the run's normalized text and mapped back to the raw words (`align_words`)

    uv run python -m authentic.eval.spans --runs v1-c   # adds v1 runs (needs the GPU the first time)
    uv run python -m authentic.eval.spans --compare v1-c-norep v1-d    # paired within-doc AUROC, by document
    uv run python -m authentic.eval.spans --polished-val v1-d          # our polished drafts vs their diff labels
"""

from __future__ import annotations

import argparse
import difflib
import itertools
import json
import pickle
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from authentic import RAW_DIR, RUNS_DIR
from authentic.data.canonical import NORMALIZERS
from authentic.eval import metrics as M

CACHE = RUNS_DIR / "spans"
_WORD = re.compile(r"\S+")
CALIB_FPR = 0.05


# ------------------------------------------------------------------------------------------- gold data


def load_docs() -> pd.DataFrame:
    """AITDNA documents with character- and word-level AI labels (span notion)."""
    raw = pd.read_parquet(RAW_DIR / "aitdna" / "span" / "test-00000-of-00001.parquet")
    rows = []
    for i, r in raw.iterrows():
        segs = list(r["data"])
        text = "".join(s["text"] for s in segs)
        char = np.concatenate(
            [np.full(len(s["text"]), s["author"] == "Bot", dtype=bool) for s in segs]
        )
        words = [(m.start(), m.end()) for m in _WORD.finditer(text)]
        wlab = np.array([char[a:b].mean() > 0.5 for a, b in words], dtype=bool)
        rows.append(
            {
                "doc_id": f"aitdna:{i}",
                "text": text,
                "words": words,
                "word_labels": wlab,
                "ai_fraction": float(wlab.mean()) if len(wlab) else 0.0,
                "model": r["metadata"]["model"],
                "human_only": bool(r["metadata"]["human_only"]),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------- methods


def _window_mean(x: np.ndarray, w: int) -> np.ndarray:
    """Centred moving average that ignores NaNs."""
    ok = ~np.isnan(x)
    k = np.ones(w)
    num = np.convolve(np.where(ok, x, 0.0), k, mode="same")
    den = np.convolve(ok.astype(float), k, mode="same")
    return np.where(den > 0, num / np.maximum(den, 1), np.nan)


def _tokens_to_words(tok_scores: np.ndarray, start, end, words) -> np.ndarray:
    """Each word gets the mean score of the tokens overlapping it."""
    out = np.full(len(words), np.nan)
    j = 0
    for wi, (a, b) in enumerate(words):
        while j < len(end) and end[j] <= a:
            j += 1
        k, vals = j, []
        while k < len(start) and start[k] < b:
            if not np.isnan(tok_scores[k]):
                vals.append(tok_scores[k])
            k += 1
        if vals:
            out[wi] = np.mean(vals)
    return out


def zeroshot_token_stats(
    docs: pd.DataFrame, detector: str = "zs-qwen35-2b", tag: str = ""
) -> dict:
    path = CACHE / f"{detector}{tag}.tokens.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    from authentic.detectors.registry import ALL_DETECTORS

    det = ALL_DETECTORS[detector]()
    stats = {d.doc_id: det.token_stats(d.text) for d in docs.itertuples()}
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(stats))
    return stats


def zeroshot_word_scores(docs, stats, kind: str, w: int) -> list[np.ndarray]:
    """Word scores from windowed token statistics. Higher = more AI-like."""
    out = []
    for d in docs.itertuples():
        s = stats[d.doc_id]
        if kind == "loglik":
            tok = _window_mean(s["ll_o"], w)
        elif kind == "binoculars":  # -(windowed log-ppl / windowed cross-entropy)
            tok = _window_mean(s["ll_p"], w) / _window_mean(s["xent"], w)
        elif (
            kind == "surprise_vs_entropy"
        ):  # -(surprisal - expected surprisal): FDG-like, per window
            tok = _window_mean(s["ll_o"] + s["ent_o"], w)
        else:
            raise ValueError(kind)
        out.append(_tokens_to_words(tok, s["start"], s["end"], d.words))
    return out


def window_texts(text: str, words, half: int) -> list[str]:
    return [
        text[words[max(0, i - half)][0] : words[min(len(words) - 1, i + half)][1]]
        for i in range(len(words))
    ]


def classifier_word_scores(
    docs, detector="desklib-deberta-v3-large", half=25, stride=5
):
    """Classifier P(AI) on a (2*half+1)-word window, computed every `stride` words and interpolated."""
    path = CACHE / f"{detector}.w{half}s{stride}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    from authentic.detectors.registry import ALL_DETECTORS

    det = ALL_DETECTORS[detector]()
    out = []
    for d in docs.itertuples():
        n = len(d.words)
        if n == 0:
            out.append(np.array([]))
            continue
        centres = np.unique(np.r_[np.arange(0, n, stride), n - 1])
        texts = window_texts(d.text, d.words, half)
        p = det.score([texts[c] for c in centres])["p_ai"]
        out.append(np.interp(np.arange(n), centres, p))
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(out))
    return out


def _key(word: str) -> str:
    return re.sub(r"\W+", "", word.lower())


def align_words(
    raw_text: str, raw_words, normalize
) -> tuple[str, list[tuple[int, int]], np.ndarray]:
    """The normalized text, its word spans, and for each of its words the index of the raw word it came from.

    Normalizing changes character positions (whitespace, dashes, quotes, edge punctuation), so words are
    matched by their letters and digits. A normalized word with no exact match is assigned within the
    unmatched stretch it falls in; a raw word nothing maps to (a lone dash, a list number) gets no score.
    """
    text = normalize(raw_text)
    words = [(m.start(), m.end()) for m in _WORD.finditer(text)]
    a = [_key(normalize(raw_text[s:e])) for s, e in raw_words]
    b = [_key(text[s:e]) for s, e in words]
    to_raw = np.full(len(words), -1, dtype=np.int64)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            to_raw[j1:j2] = np.arange(i1, i2)
        elif op == "replace":
            to_raw[j1:j2] = i1 + (np.arange(j2 - j1) * (i2 - i1)) // (j2 - j1)
        elif op == "insert":
            to_raw[j1:j2] = max(i1 - 1, 0)
    return text, words, to_raw


def v1_token_stats(docs: pd.DataFrame, run: str, tag: str = "") -> dict:
    """Per document: the run's normalized text, token offsets in it, and token-head class probabilities.
    `tag` names the document set in the cache file (empty for AITDNA)."""
    path = CACHE / f"authentic-{run}{tag}.tokens.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    from authentic.model.train import load_run, predict_tokens

    model, tok, normalize = load_run(run)
    stats = {}
    for d in docs.itertuples():
        text = normalize(d.text)
        probs, offsets = predict_tokens(model, tok, text)
        stats[d.doc_id] = {
            "text": text,
            "probs": probs,
            "start": offsets[:, 0],
            "end": offsets[:, 1],
        }
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(stats))
    return stats


def v1_word_scores(docs, stats, normalize, w: int = 1) -> list[np.ndarray]:
    """P(not human) per raw word from a v1 token head, optionally averaged over a `w`-token window."""
    out = []
    for d in docs.itertuples():
        s = stats[d.doc_id]
        text, words, to_raw = align_words(d.text, d.words, normalize)
        assert text == s["text"], f"{d.doc_id}: normalizer changed since scoring"
        tok = 1.0 - s["probs"][:, 0].astype(np.float64)
        if w > 1:
            tok = _window_mean(tok, w)
        canon = _tokens_to_words(tok, s["start"], s["end"], words)
        num, den = np.zeros(len(d.words)), np.zeros(len(d.words))
        ok = (to_raw >= 0) & ~np.isnan(canon)
        np.add.at(num, to_raw[ok], canon[ok])
        np.add.at(den, to_raw[ok], 1)
        out.append(np.where(den > 0, num / np.maximum(den, 1), np.nan))
    return out


# --------------------------------------------------------------------------------------------- metrics


def _boundaries(lab: np.ndarray) -> np.ndarray:
    return np.flatnonzero(lab[1:] != lab[:-1]) + 1


def evaluate(docs: pd.DataFrame, scores: list[np.ndarray]) -> dict[str, float]:
    # NaN words (no token coverage) get the document's mean score
    scores = [
        np.where(np.isnan(s), np.nanmean(s) if np.isfinite(s).any() else 0, s)
        for s in scores
    ]
    y = np.concatenate(list(docs.word_labels))
    s = np.concatenate(scores)
    human_only = np.concatenate(
        [
            np.full(len(lab), ho)
            for lab, ho in zip(docs.word_labels, docs.ai_fraction == 0)
        ]
    )
    t = np.quantile(s[human_only], 1 - CALIB_FPR)
    pred = s > t

    def f1(p):
        tp = (p & y).sum()
        return 2 * tp / max(p.sum() + y.sum(), 1)

    hits_g = hits_p = n_g = n_p = 0
    fracs_pred, within, i = [], [], 0
    for lab, sc in zip(docs.word_labels, scores):
        p = pred[i : i + len(lab)]
        i += len(lab)
        fracs_pred.append(p.mean() if len(p) else 0.0)
        if 0 < lab.mean() < 1:
            within.append(M.auroc(lab, sc) if np.ptp(sc) > 0 else 0.5)
        gb, pb = _boundaries(lab), _boundaries(p)
        n_g, n_p = n_g + len(gb), n_p + len(pb)
        if len(gb) and len(pb):
            dist = np.abs(gb[:, None] - pb[None, :])
            hits_g += int((dist.min(axis=1) <= 5).sum())
            hits_p += int((dist.min(axis=0) <= 5).sum())
    rec, prec = hits_g / max(n_g, 1), hits_p / max(n_p, 1)
    gold = docs.ai_fraction.to_numpy()
    return {
        "word AUROC": M.auroc(y, s),
        "within-doc AUROC": float(np.mean(within)),
        "span F1": f1(pred),
        "boundary F1@5": 2 * rec * prec / max(rec + prec, 1e-9),
        "fraction MAE": float(np.mean(np.abs(np.array(fracs_pred) - gold))),
        "fraction Spearman": float(spearmanr(fracs_pred, gold).statistic),
    }


def run(runs: tuple[str, ...] = ()) -> pd.DataFrame:
    docs = load_docs()
    results = {}
    # Chance reference: independent random scores per word
    rng = np.random.default_rng(0)
    results["random scores"] = [rng.random(len(w)) for w in docs.word_labels]
    # Document-level detector broadcast to every word (from cached baseline scores)
    from authentic.eval.run import load_scores

    broadcast = [("desklib-deberta-v3-large", "p_ai"), ("zs-qwen35-2b", "loglik")]
    for det, col in broadcast + [(f"authentic-{r}", "p_ai") for r in runs]:
        sc = load_scores("aitdna", det)
        if sc is not None:
            m = dict(zip(sc.id.str.removesuffix("@full"), sc[col]))
            results[f"doc broadcast: {det}/{col}"] = [
                np.full(len(w), m.get(i, np.nan))
                for i, w in zip(docs.doc_id, docs.words)
            ]
    stats = zeroshot_token_stats(docs)
    for kind in ("loglik", "binoculars", "surprise_vs_entropy"):
        for w in (16, 64):
            results[f"zs-qwen35-2b/{kind}/window{w}"] = zeroshot_word_scores(
                docs, stats, kind, w
            )
    results["desklib/window51"] = classifier_word_scores(docs)
    for r in runs:
        cfg = json.loads((RUNS_DIR / "models" / r / "config.json").read_text())
        normalize = NORMALIZERS[cfg.get("normalize", "none")]
        stats = v1_token_stats(docs, r)
        for w in (1, 16, 64):
            name = f"authentic-{r}/token head" + (f"/window{w}" if w > 1 else "")
            results[name] = v1_word_scores(docs, stats, normalize, w)
    rows = [{"method": k, **evaluate(docs, v)} for k, v in results.items()]
    return pd.DataFrame(rows)


def within_doc(docs: pd.DataFrame, scores: list[np.ndarray]) -> np.ndarray:
    """Within-document AUROC per mixed document (the per-document values `evaluate` averages)."""
    out = []
    for lab, sc in zip(docs.word_labels, scores):
        if 0 < lab.mean() < 1:
            sc = np.where(
                np.isnan(sc), np.nanmean(sc) if np.isfinite(sc).any() else 0, sc
            )
            out.append(M.auroc(lab, sc) if np.ptp(sc) > 0 else 0.5)
    return np.array(out)


def _paired(
    a: np.ndarray, b: np.ndarray, n: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of b - a with a 95% bootstrap interval, resampling documents."""
    rng, d = np.random.default_rng(seed), b - a
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(d.mean()), float(lo), float(hi)


_SENTENCE_END = re.compile(r"[.!?][\"')\]]*$")


def sentence_ids(text: str, words: list[tuple[int, int]]) -> np.ndarray:
    """A sentence number per word: a sentence ends after a word ending in . ! or ? (closing quotes and brackets
    allowed), or at a line break."""
    ids, k = np.zeros(len(words), dtype=int), 0
    for i, (a, b) in enumerate(words):
        ids[i] = k
        nxt = words[i + 1][0] if i + 1 < len(words) else len(text)
        if _SENTENCE_END.search(text[a:b]) or "\n" in text[b:nxt]:
            k += 1
    return ids


def sentence_vote(docs: pd.DataFrame, scores: list[np.ndarray]) -> list[np.ndarray]:
    """Each word takes its sentence's mean score (NaN words left out of the mean): Pangram 4's sentence-level
    voting, as a mean over the token head's probabilities rather than a majority of hard labels."""
    out = []
    for d, sc in zip(docs.itertuples(), scores):
        ids = sentence_ids(d.text, d.words)
        mean = pd.Series(sc).groupby(ids).transform("mean").to_numpy()
        out.append(np.where(np.isnan(mean), sc, mean))
    return out


def sentence_vote_report(run: str) -> pd.DataFrame:
    """The run's token head with and without sentence voting, on every document set its token scores are cached
    for (AITDNA, validation splices, test splices). Paired within-document AUROC difference, by document."""
    cfg = json.loads((RUNS_DIR / "models" / run / "config.json").read_text())
    normalize = NORMALIZERS[cfg.get("normalize", "none")]
    sets = {
        "aitdna": ("", load_docs),
        "val splices": (SPLICE_TAG, lambda: load_splice_docs()),
        "test splices": (
            SPLICE_TEST_TAG,
            lambda: load_splice_docs(test_splice_frame()),
        ),
    }
    rows = []
    for name, (tag, load) in sets.items():
        if not (CACHE / f"authentic-{run}{tag}.tokens.pkl").exists():
            continue
        docs = load()
        raw = v1_word_scores(docs, v1_token_stats(docs, run, tag=tag), normalize)
        voted = sentence_vote(docs, raw)
        diff, lo, hi = _paired(within_doc(docs, raw), within_doc(docs, voted))
        for method, sc in (("token head", raw), ("sentence vote", voted)):
            rows.append({"set": name, "method": method, **evaluate(docs, sc)})
        rows.append(
            {
                "set": name,
                "method": "vote - raw, within-doc AUROC",
                "within-doc AUROC": diff,
                "lo": lo,
                "hi": hi,
            }
        )
    return pd.DataFrame(rows)


def compare(runs: tuple[str, ...]) -> pd.DataFrame:
    """Within-document AUROC on AITDNA for each run's token head (no window), paired by document, against the
    first run and against the best zero-shot baseline localizer (log-likelihood over 64 tokens)."""
    docs = load_docs()
    ref = {
        "zs-qwen35-2b/loglik/window64": zeroshot_word_scores(
            docs, zeroshot_token_stats(docs), "loglik", 64
        )
    }
    per = {k: within_doc(docs, v) for k, v in ref.items()}
    for r in runs:
        cfg = json.loads((RUNS_DIR / "models" / r / "config.json").read_text())
        scores = v1_word_scores(
            docs, v1_token_stats(docs, r), NORMALIZERS[cfg.get("normalize", "none")]
        )
        per[r] = within_doc(docs, scores)
    rows = []
    for r in runs:
        for base in (runs[0], *ref):
            if base != r:
                diff, lo, hi = _paired(per[base], per[r])
                rows.append(
                    {
                        "run": r,
                        "against": base,
                        "run_auroc": per[r].mean(),
                        "against_auroc": per[base].mean(),
                        "diff": diff,
                        "lo": lo,
                        "hi": hi,
                        "n_docs": len(per[r]),
                    }
                )
    return pd.DataFrame(rows)


def polished_val(run: str) -> dict[str, float]:
    """The run's token head on our polished validation drafts, against word labels from the same diff the
    training targets use (`authentic.data.editspans`). In-distribution: same generators, same edit prompts."""
    from authentic import DATA_DIR
    from authentic.data.editspans import char_to_word, word_labels

    v = pd.read_parquet(DATA_DIR / "train" / "val.parquet")
    pol = v[v.workflow == "polish"]
    source = v[v.workflow == "human"].set_index("human_doc_id").text
    path = CACHE / f"authentic-{run}.val-polish.pkl"
    if path.exists():
        stats = pickle.loads(path.read_bytes())
    else:
        from authentic.model.train import load_run, predict_tokens

        model, tok, normalize = load_run(run)
        stats = {}
        for d in pol.itertuples():
            text = normalize(d.text)
            probs, offsets = predict_tokens(model, tok, text)
            stats[d.id] = {
                "text": text,
                "source": normalize(source[d.human_doc_id]),
                "probs": probs,
                "offsets": offsets,
            }
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(stats))
    labs, scores, change = [], [], []
    for d in pol.itertuples():
        s = stats[d.id]
        lab = word_labels(s["source"], s["text"]).astype(int)
        words = char_to_word(s["text"])
        first = [
            min(a + (s["text"][a] == " "), b - 1) if b > a else a
            for a, b in s["offsets"]
        ]
        idx = (
            words[np.clip(first, 0, len(s["text"]) - 1)]
            if len(first)
            else np.zeros(0, int)
        )
        tok = 1.0 - s["probs"][:, 0].astype(np.float64)
        num, den = np.bincount(idx, tok, len(lab)), np.bincount(idx, minlength=len(lab))
        sc = np.where(den > 0, num / np.maximum(den, 1), np.nan)
        labs.append(lab)
        scores.append(np.where(np.isnan(sc), np.nanmean(sc), sc))
        change.append(d.change)
    y, s = np.concatenate(labs), np.concatenate(scores)
    within = [
        M.auroc(l, c) if np.ptp(c) > 0 else 0.5
        for l, c in zip(labs, scores)
        if 0 < l.mean() < 1
    ]
    true, pred = (
        np.array([l.mean() for l in labs]),
        np.array([(c > 0.5).mean() for c in scores]),
    )
    return {
        "docs": len(labs),
        "word AUROC": M.auroc(y, s),
        "within-doc AUROC": float(np.mean(within)),
        "assisted share MAE": float(np.mean(np.abs(pred - true))),
        "assisted share Spearman": float(spearmanr(pred, true).statistic),
        "assisted share vs change, Spearman": float(
            spearmanr(pred, np.nan_to_num(change, nan=0.5)).statistic
        ),
    }


SPLICE_TAG = ".val-splice"
SPLICE_TEST_TAG = ".test-splice"


def test_splice_frame() -> pd.DataFrame:
    """Kept test splices (`round2 --pool test`: held-out GPT family and Opus, on test-pool humans) and their human
    sources, in validation's columns, for `load_splice_docs`."""
    from authentic.data import round2, workdocs

    g = round2.load("test")
    g = g[g.keep]
    humans = pd.read_parquet(workdocs.POOLS["test"] / "humans.parquet")
    humans = humans[humans.doc_id.isin(g.human_doc_id)]
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "id": g.generator + ":splice:" + g.human_doc_id,
                    "text": g.text,
                    "workflow": "splice",
                    "human_doc_id": g.human_doc_id,
                    "generator": g.generator,
                }
            ),
            pd.DataFrame(
                {
                    "id": "human:" + humans.doc_id,
                    "text": humans.text,
                    "workflow": "human",
                    "human_doc_id": humans.doc_id,
                    "generator": "human",
                }
            ),
        ],
        ignore_index=True,
    )


def load_splice_docs(val: pd.DataFrame | None = None) -> pd.DataFrame:
    """Our validation splices (round 2) in `load_docs`'s format, plus their human sources as human-only documents
    (they set the threshold for span F1 and boundaries). Word labels come from the diff against the human source
    (`editspans.splice_labels`), which matches the stored passage offsets on 99.5% of words."""
    from authentic import DATA_DIR
    from authentic.data.editspans import GENERATED, splice_labels

    v = pd.read_parquet(DATA_DIR / "train" / "val.parquet") if val is None else val
    sp = v[v.workflow == "splice"]
    source = v[v.workflow == "human"].set_index("human_doc_id")
    rows = []
    for d in sp.itertuples():
        text = d.text
        lab = splice_labels(source.text[d.human_doc_id], text) == GENERATED
        char, pos = np.zeros(len(text), dtype=bool), 0
        for w, ai in zip(text.split(" "), lab):
            char[pos : pos + len(w)] = ai
            pos += len(w) + 1
        words = [(m.start(), m.end()) for m in _WORD.finditer(text)]
        wlab = np.array([char[a:b].mean() > 0.5 for a, b in words], dtype=bool)
        rows.append(
            {
                "doc_id": d.id,
                "text": text,
                "words": words,
                "word_labels": wlab,
                "ai_fraction": float(wlab.mean()) if len(wlab) else 0.0,
                "model": d.generator,
            }
        )
    for doc in sp.human_doc_id.unique():
        text = source.text[doc]
        words = [(m.start(), m.end()) for m in _WORD.finditer(text)]
        rows.append(
            {
                "doc_id": source.id[doc],
                "text": text,
                "words": words,
                "word_labels": np.zeros(len(words), dtype=bool),
                "ai_fraction": 0.0,
                "model": "human",
            }
        )
    return pd.DataFrame(rows)


def splice_val(
    runs: tuple[str, ...], test: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(metrics per method, paired within-document AUROC, within-document AUROC by generator) on our validation
    splices, or with `test` on the held-out test splices: each run's token head (no window), and Qwen3.5-2B
    log-likelihood over 64 tokens, paired by document against the first run and it."""
    docs = load_splice_docs(test_splice_frame() if test else None)
    tag = SPLICE_TEST_TAG if test else SPLICE_TAG
    zs = "zs-qwen35-2b/loglik/window64"
    scores = {
        zs: zeroshot_word_scores(
            docs, zeroshot_token_stats(docs, tag=tag), "loglik", 64
        )
    }
    for r in runs:
        cfg = json.loads((RUNS_DIR / "models" / r / "config.json").read_text())
        st = v1_token_stats(docs, r, tag=tag)
        scores[r] = v1_word_scores(docs, st, NORMALIZERS[cfg.get("normalize", "none")])
    table = pd.DataFrame(
        [{"method": k, **evaluate(docs, v)} for k, v in scores.items()]
    )
    per = {k: within_doc(docs, v) for k, v in scores.items()}
    pairs = []
    for r in runs:
        for base in (runs[0], zs):
            if base != r:
                diff, lo, hi = _paired(per[base], per[r])
                pairs.append(
                    {
                        "run": r,
                        "against": base,
                        "run_auroc": per[r].mean(),
                        "against_auroc": per[base].mean(),
                        "diff": diff,
                        "lo": lo,
                        "hi": hi,
                        "n_docs": len(per[r]),
                    }
                )
    model = docs.model[[0 < f < 1 for f in docs.ai_fraction]].to_numpy()
    by_model = pd.DataFrame(
        {k: pd.Series(v).groupby(model).mean() for k, v in per.items()}
    ).assign(n_docs=pd.Series(model).value_counts())
    return table, pd.DataFrame(pairs), by_model


def summary(docs: pd.DataFrame | None = None) -> str:
    docs = load_docs() if docs is None else docs
    mixed = docs[(docs.ai_fraction > 0) & (docs.ai_fraction < 1)]
    seg_lens = []
    for lab in mixed.word_labels:
        b = np.r_[0, _boundaries(lab), len(lab)]
        seg_lens += [(lab[a], e - a) for a, e in itertools.pairwise(b)]
    ai_runs = np.array([n for is_ai, n in seg_lens if is_ai])
    return (
        f"{len(docs)} documents ({len(mixed)} mixed, {int((docs.ai_fraction == 0).sum())} human-only, "
        f"{int((docs.ai_fraction == 1).sum())} AI-only), {sum(map(len, docs.word_labels))} words, "
        f"{np.concatenate(list(docs.word_labels)).mean():.0%} AI (so labeling every word AI already gets span F1 "
        f"{2 * np.concatenate(list(docs.word_labels)).mean() / (1 + np.concatenate(list(docs.word_labels)).mean()):.2f}). In mixed documents, AI runs have a median "
        f"length of {int(np.median(ai_runs))} words; {np.mean(ai_runs <= 2):.0%} of AI runs are 1–2 words."
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--runs", nargs="*", default=[], help="v1 runs in runs/models to add"
    )
    ap.add_argument(
        "--compare",
        nargs="+",
        help="paired within-document AUROC of these runs (first = control)",
    )
    ap.add_argument(
        "--polished-val", nargs="+", help="token head on our polished validation drafts"
    )
    ap.add_argument(
        "--splice-val",
        nargs="+",
        help="token heads on our validation splices (first = control)",
    )
    ap.add_argument(
        "--splice-test",
        nargs="+",
        help="token heads on the held-out test splices (GPT family, Opus; first = control)",
    )
    ap.add_argument(
        "--sentence-vote",
        nargs="+",
        help="token heads with and without sentence voting, on cached token scores (no GPU)",
    )
    args = ap.parse_args()
    if args.sentence_vote:
        for r in args.sentence_vote:
            print(r)
            print(sentence_vote_report(r).round(3).to_string(index=False))
        return
    if args.splice_val or args.splice_test:
        test = bool(args.splice_test)
        table, pairs, by_model = splice_val(
            tuple(args.splice_test or args.splice_val), test
        )
        print(summary(load_splice_docs(test_splice_frame() if test else None)))
        print(table.round(3).to_string(index=False))
        print(pairs.round(4).to_string(index=False))
        print(by_model.round(3).to_string())
        return
    if args.compare or args.polished_val:
        if args.compare:
            print(compare(tuple(args.compare)).round(4).to_string(index=False))
        for r in args.polished_val or ():
            print(r, {k: round(v, 4) for k, v in polished_val(r).items()})
        return
    print(summary())
    df = run(tuple(args.runs))
    CACHE.mkdir(parents=True, exist_ok=True)
    df.to_csv(CACHE / "metrics.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
