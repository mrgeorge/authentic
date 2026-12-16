"""Scoring backends behind `/score`.

- `StubBackend` (default): deterministic fake output seeded from a hash of the text, with spans on sentence
  boundaries and a configurable latency, and made-up bands so every verdict turns up. No model, no GPU; for
  building the app.
- `V1Backend`: a trained v1 run (`authentic.detectors.authentic_mlx`, sliding windows) plus its token head
  (`authentic.model.train.predict_tokens`), with token offsets mapped back to the raw text the way
  `authentic.eval.spans.align_words` does. Uses the run's calibrated bands when it has them
  (`authentic.server.calibration`), else its stored threshold. Refuses to load while a training or scoring job
  holds the GPU.

Both return, per text with enough words, (raw p_ai, involvement, spans); `Scorer` adds the temperature, the
bands and the shared verdict rules.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from authentic.server import calibration as cal
from authentic.server.calibration import Bucket, Calibration
from authentic.server.schema import OperatingPoint, ScoreItem, ScoreResult, Span
from authentic.server.thresholds import StoredThreshold, check_matches, lookup
from authentic.server.verdict import (
    MIXED_INVOLVEMENT,
    band_verdict,
    enough_signal,
    spans_from_word_probs,
    strength,
    verdict,
    word_offsets,
)

Scores = tuple[float, float, list[Span]]

# ------------------------------------------------------------------------------------------- GPU guard

# `authentic.score` / `authentic-score` is the file-scoring command (`authentic.score`): it loads the model too.
GPU_JOBS = (
    "authentic.model.train",
    "authentic.eval",
    "post_scores",
    "authentic.score",
    "authentic-score",
)


class GPUBusy(RuntimeError):
    pass


def gpu_jobs(
    run: Callable[..., subprocess.CompletedProcess] | None = None,
) -> list[str]:
    """`pid command` lines of running training or scoring jobs (`pgrep -fl`), excluding this process."""
    run = run or subprocess.run
    pattern = "|".join(re.escape(j) for j in GPU_JOBS)
    out = run(["pgrep", "-fl", pattern], capture_output=True, text=True, check=False)
    mine = {os.getpid(), os.getppid()}
    lines = []
    for line in out.stdout.splitlines():
        pid, _, _ = line.strip().partition(" ")
        if pid.isdigit() and int(pid) not in mine:
            lines.append(line.strip())
    return lines


def guard_gpu(run: Callable[..., subprocess.CompletedProcess] | None = None) -> None:
    jobs = gpu_jobs(run)
    if jobs:
        listing = "\n  ".join(j[:160] for j in jobs)
        raise GPUBusy(
            "a training or scoring job holds the GPU (one model at a time); wait for it to finish or use the "
            f"stub backend:\n  {listing}"
        )


# ------------------------------------------------------------------------------------------------ stub


_SENTENCE_END = re.compile(r"[.!?][\"'”’)\]]*$")


def sentence_ids(text: str, words: list[tuple[int, int]]) -> list[int]:
    """A sentence id per word: a new sentence starts after a word ending in . ! ? or across a line break."""
    ids, cur = [], 0
    for i, (a, b) in enumerate(words):
        if i and (
            _SENTENCE_END.search(text[words[i - 1][0] : words[i - 1][1]])
            or "\n" in text[words[i - 1][1] : a]
        ):
            cur += 1
        ids.append(cur)
    return ids


class StubBackend:
    """Fake but stable scores: the same text always gets the same verdict and spans.

    A text's hash picks an archetype (about half human, a third AI, the rest mixed), P(AI) and involvement
    consistent with it at the stub's bands, and a class for each sentence. About one human or AI text in seven
    then gets a P(AI) between the bands instead (`unsure`).
    """

    name = "stub"
    model = "authentic-stub"
    version = "stub-1"

    def __init__(
        self,
        latency_ms: float = 150.0,
        threshold: float = 0.62,
        human_below: float = 0.38,
    ):
        if not 0 < human_below < threshold < 1:
            raise ValueError(
                f"the stub needs 0 < human_below ({human_below}) < threshold ({threshold}) < 1"
            )
        self.latency_ms = latency_ms
        self.threshold = threshold
        self.human_below = human_below
        self.calibration = Calibration(
            buckets=(Bucket(75, None, 1.0, threshold, human_below),),
            alpha_human=0.01,
            alpha_ai=0.05,
            source="stub: made-up bands",
            calibrated=False,
        )

    def score_texts(self, texts: Sequence[str], spans: bool = True) -> list[Scores]:
        if self.latency_ms:
            time.sleep(self.latency_ms / 1000)
        out = [self._one(t) for t in texts]
        return out if spans else [(p, inv, []) for p, inv, _ in out]

    def _one(self, text: str) -> Scores:
        seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")
        rng = np.random.default_rng(seed)
        t = self.threshold
        kind = rng.choice(["human", "ai", "mixed"], p=[0.5, 0.3, 0.2])
        if kind == "human":
            p, inv = (
                float(rng.uniform(0.01, self.human_below - 0.01)),
                float(rng.uniform(0.0, 0.25)),
            )
        elif kind == "ai":
            p, inv = (
                float(rng.uniform(t + 0.01, 0.995)),
                float(rng.uniform(MIXED_INVOLVEMENT + 0.05, 1.0)),
            )
        else:
            p, inv = (
                float(rng.uniform(t + 0.01, 0.95)),
                float(rng.uniform(0.15, MIXED_INVOLVEMENT - 0.05)),
            )

        words = word_offsets(text)
        sent = np.array(sentence_ids(text, words))
        n_sent = int(sent.max()) + 1
        if kind == "human":
            cls = np.where(rng.random(n_sent) < 0.1, 1, 0)
        elif kind == "ai":
            cls = np.where(rng.random(n_sent) < 0.2, 1, 2)
        else:  # one contiguous AI block covering about `inv` of the sentences, some assisted sentences elsewhere
            cls = np.where(rng.random(n_sent) < 0.15, 1, 0)
            k = max(1, round(inv * n_sent))
            a = int(rng.integers(0, n_sent - k + 1))
            cls[a : a + k] = 2
        conf = rng.uniform(0.55, 0.95, n_sent)
        probs = np.empty((len(words), 3))
        for i, s in enumerate(sent):
            probs[i] = (1 - conf[s]) / 2
            probs[i, cls[s]] = conf[s]
        if (
            kind != "mixed" and rng.random() < 0.15
        ):  # drawn last, so the draws above don't depend on it
            p = float(rng.uniform(self.human_below + 0.01, t - 0.01))
        return (
            round(p, 4),
            round(inv, 4),
            spans_from_word_probs(words, probs, min_run=1),
        )


# ------------------------------------------------------------------------------------------------- v1


def raw_word_probs(
    n_raw: int,
    norm_words: list[tuple[int, int]],
    to_raw: np.ndarray,
    tok_probs: np.ndarray,
    tok_start: np.ndarray,
    tok_end: np.ndarray,
) -> np.ndarray:
    """Token-head class probabilities (tokens of the normalized text) -> per raw word (n_raw x 3).

    A normalized word gets the mean of the tokens overlapping it (`authentic.eval.spans._tokens_to_words`);
    a raw word gets the mean of the normalized words that came from it (`align_words`' `to_raw`). Raw words
    nothing maps to (a lone dash, a list number, an emoji) are NaN.
    """
    from authentic.eval.spans import _tokens_to_words

    n_cls = tok_probs.shape[1]
    canon = np.stack(
        [
            _tokens_to_words(
                tok_probs[:, c].astype(np.float64), tok_start, tok_end, norm_words
            )
            for c in range(n_cls)
        ],
        axis=1,
    ).reshape(len(norm_words), n_cls)
    num, den = np.zeros((n_raw, n_cls)), np.zeros(n_raw)
    ok = (to_raw >= 0) & ~np.isnan(canon).any(axis=1)
    np.add.at(num, to_raw[ok], canon[ok])
    np.add.at(den, to_raw[ok], 1)
    out = np.full((n_raw, n_cls), np.nan)
    has = den > 0
    out[has] = num[has] / den[has, None]
    return out


def map_token_spans(
    raw_text: str,
    normalize,
    tok_probs: np.ndarray,
    offsets: np.ndarray,
    min_run: int = 3,
) -> list[Span]:
    """Spans in raw-text offsets from token-head output on `normalize(raw_text)`."""
    from authentic.eval.spans import align_words

    raw_words = word_offsets(raw_text)
    _, norm_words, to_raw = align_words(raw_text, raw_words, normalize)
    probs = raw_word_probs(
        len(raw_words), norm_words, to_raw, tok_probs, offsets[:, 0], offsets[:, 1]
    )
    return spans_from_word_probs(raw_words, probs, min_run=min_run)


def backend_windows() -> tuple[int, int]:
    """(window, stride) that `predict_windowed` reads with: `train.MAX_TOKENS` and `train.windows`' default."""
    import inspect

    from authentic.model import train

    return train.MAX_TOKENS, inspect.signature(train.windows).parameters[
        "stride"
    ].default


class V1Backend:
    """P(AI) is the maximum over 512-token windows (`predict_windowed`), so its bands, or a threshold, must be
    set on max-over-windows scores (`authentic.server.calibration`, `authentic.server.thresholds`); the backend
    refuses any other.

    The run's `calibration.json` is used when it has one, unless `threshold` is given or `calibrate` is False;
    otherwise the stored 1%-FPR threshold, with no `unsure` band."""

    name = "v1"
    aggregation = "max"

    def __init__(
        self,
        run: str = "v1-j",
        threshold: StoredThreshold | None = None,
        check_gpu: bool = True,
        root: Path | None = None,
        calibrate: bool = True,
    ):
        import authentic

        if (
            root is not None
        ):  # e.g. the main checkout, when serving from a worktree without runs/ and data/
            authentic.RUNS_DIR, authentic.DATA_DIR = root / "runs", root / "data"
        run_dir = authentic.RUNS_DIR / "models" / run

        # Settle the operating point first: a mismatch should stop us before any GPU check or model load.
        window, stride = backend_windows()
        bands = run_dir / "calibration.json"
        self.calibration: Calibration | None = None
        self.operating_point: StoredThreshold | None = None
        self.threshold: float | None = None
        if threshold is None and calibrate and bands.exists():
            self.calibration = cal.load(bands, window, stride)
        else:
            self.operating_point = threshold if threshold is not None else lookup(run)
            check_matches(self.operating_point, self.aggregation, window, stride)
            self.threshold = self.operating_point.threshold

        if not (run_dir / "weights.safetensors").exists():
            raise FileNotFoundError(
                f"{run_dir} has no weights. runs/ is local-only: run the server from the main checkout, or "
                "pass --root with the checkout that has them."
            )
        if check_gpu:
            guard_gpu()
        if root is not None:
            from authentic.model import train

            train.RUNS = authentic.RUNS_DIR / "models"  # load_run reads this constant
        cfg = json.loads((run_dir / "config.json").read_text())
        self.model = f"authentic-{run}"
        self.version = (
            f"{run}@{cfg.get('git', '?')}/{cfg.get('normalize', 'none')}/windowed-max"
            + ("/bands" if self.calibration else "")
        )
        from authentic.detectors.authentic_mlx import AuthenticMLX

        # MLX streams belong to the thread that made them ("There is no Stream(cpu, 0) in current thread"), and
        # the server calls us from its worker threads. So one thread loads the model and does all the scoring,
        # which also runs requests one at a time.
        self._mlx = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")
        self.det = self._mlx.submit(
            AuthenticMLX, run, f"authentic-{run}-win", windows=True
        ).result()

    def score_texts(self, texts: Sequence[str], spans: bool = True) -> list[Scores]:
        return self._mlx.submit(self._score, list(texts), spans).result()

    def _score(self, texts: list[str], spans: bool = True) -> list[Scores]:
        """Spans take a second pass over each text with the token head; `spans=False` skips it (and returns
        none), for callers that only want the verdicts."""
        import mlx.core as mx

        from authentic.model.train import predict_tokens

        doc = self.det.score(texts)
        out = []
        for i, raw in enumerate(texts):
            found = []
            if spans:
                probs, offsets = predict_tokens(
                    self.det.model, self.det.tokenizer, self.det.normalize(raw)
                )
                found = map_token_spans(raw, self.det.normalize, probs, offsets)
            # P(AI) unrounded: the Scorer scales it by the bucket's temperature before rounding
            out.append(
                (float(doc["p_ai"][i]), round(float(doc["involvement"][i]), 4), found)
            )
        mx.clear_cache()
        return out


# ----------------------------------------------------------------------------------------------- scorer


@dataclass
class Scorer:
    """A backend plus the shared verdict rules (`authentic.server.verdict`): the backend's bands when it has
    them (`calibration`), else its single threshold."""

    backend: StubBackend | V1Backend
    mixed_involvement: float = MIXED_INVOLVEMENT
    fpr: float = 0.01

    def _threshold_point(self) -> OperatingPoint:
        b = self.backend
        stored = getattr(b, "operating_point", None)
        return OperatingPoint(
            threshold=b.threshold,
            fpr=stored.fpr if stored else self.fpr,
            aggregation=stored.aggregation if stored else None,
            calibrated=False,
        )

    def _band_point(self, c: Calibration, k: Bucket) -> OperatingPoint:
        return OperatingPoint(
            threshold=k.ai_above,
            fpr=c.alpha_human,
            human_below=k.human_below,
            fnr=c.alpha_ai,
            temperature=k.temperature,
            bucket_min_words=k.min_words,
            bucket_max_words=k.max_words,
            aggregation=getattr(self.backend, "aggregation", None),
            calibrated=c.calibrated,
        )

    def score(
        self, items: Sequence[ScoreItem], spans: bool = True
    ) -> list[ScoreResult]:
        """Verdicts for `items`; with `spans=False` the backend skips the token head and every result has
        empty `spans`."""
        b = self.backend
        c: Calibration | None = getattr(b, "calibration", None)
        n_words = [len(it.text.split()) for it in items]
        todo = [
            i
            for i, n in enumerate(n_words)
            if enough_signal(n) and (c is None or c.bucket(n) is not None)
        ]
        scored = (
            dict(zip(todo, b.score_texts([items[i].text for i in todo], spans=spans)))
            if todo
            else {}
        )
        plain = (
            self._threshold_point() if c is None else self._band_point(c, c.buckets[0])
        )
        results = []
        for i, it in enumerate(items):
            common = {
                "id": it.id,
                "n_words": n_words[i],
                "model": b.model,
                "version": b.version,
            }
            if i not in scored:
                results.append(
                    ScoreResult(
                        verdict="not_enough_signal", operating_point=plain, **common
                    )
                )
                continue
            p, inv, spans = scored[i]
            if c is None:
                p = round(p, 4)
                v, st, op = (
                    verdict(p, inv, b.threshold, self.mixed_involvement),
                    strength(p, b.threshold),
                    plain,
                )
            else:
                k = c.bucket(n_words[i])
                p = round(k.scale(p), 4)
                band = k.band(p)
                v = band_verdict(band, inv, self.mixed_involvement)
                st = (
                    None
                    if band == "unsure"
                    else strength(p, k.ai_above if band == "ai" else k.human_below)
                )
                op = self._band_point(c, k)
            results.append(
                ScoreResult(
                    verdict=v,
                    strength=st,
                    p_ai=p,
                    involvement=inv,
                    spans=spans,
                    operating_point=op,
                    **common,
                )
            )
        return results
