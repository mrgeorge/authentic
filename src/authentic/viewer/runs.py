"""Each run's view of an example: document scores, the badge its operating point gives, and token-head output.

Document scores, merged per (set, run), later sources winning:
1. `runs/scores/<set>/authentic-<run>.parquet`: P(AI) and involvement on the first 512 tokens;
2. `runs/check-<run>/mlx-win.parquet` (v1-j's browser check): P(AI) as the max over windows, longer val rows only;
3. `runs/scores/<set>/authentic-<run>-win.parquet`: the max over 512-token windows (stride 384);
4. external validation only: the run's training-time predictions at its selected step (`preds/ext-step*.parquet`,
   first 512 tokens, a 2,000-row subsample, no involvement);
5. `runs/viewer/scores/<set>/<run>.parquet`: what the viewer scored (max over windows, as the server).

A text of at most 512 tokens has one window, so 1 and 3 agree on it. Every file is re-read when it changes on
disk, so scores that another job writes show up without a restart.

The badge follows the server (`authentic.server`): the run's calibrated bands (`runs/models/<run>/calibration.json`)
when it has them, else one 1%-FPR threshold: the stored one (`authentic.server.thresholds`) or, failing that, the
1%-FPR rule (`model.calibration.upper_threshold`) on the run's validation humans.

Token-head output, per raw word of the text as shown: the spans the server returns (3-class runs voted by sentence,
`server.verdict.spans_from_word_probs`) and each word's class probabilities (for the heat view). From
`runs/viewer/spans/<set>/<run>.pkl` (scored by the viewer), else the span evaluation's caches in `runs/spans/`
(val splices and polished drafts, test splices, AITDNA), mapped onto the text the way the server does.
"""

from __future__ import annotations

import functools
import json
import math
import pickle
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import authentic
from authentic.viewer import sets

TONE = {
    "ai": "ai",
    "mixed": "ai",
    "human": "human",
    "unsure": "unsure",
    "not_enough_signal": "idle",
}
MIN_WORDS = 75
VIEWER_SOURCE = "viewer"


def runs_dir() -> Path:
    return authentic.RUNS_DIR


def cache_dir() -> Path:
    return authentic.RUNS_DIR / "viewer"


def available_runs() -> list[str]:
    root = runs_dir() / "models"
    return [
        p.name
        for p in sorted(root.iterdir())
        if (p / "weights.safetensors").exists()
        and (p / "config.json").exists()
        and "smoke" not in p.name
    ]


@functools.cache
def config(run: str) -> dict:
    return json.loads((runs_dir() / "models" / run / "config.json").read_text())


def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except FileNotFoundError:
        return 0.0


_lock = threading.Lock()


# ----------------------------------------------------------------------------------------- doc scores


def _read(path: Path, agg: str, source: str) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    if "p_ai" not in df and "p_full" in df:
        df = df.rename(columns={"p_full": "p_ai"})
    keep = [c for c in ("id", "p_ai", "involvement") if c in df]
    df = df[keep].drop_duplicates("id", keep="last").set_index("id")
    df["agg"], df["source"] = agg, source
    return df


def _merge(frames: list[pd.DataFrame | None]) -> pd.DataFrame:
    cols = ["p_ai", "involvement", "agg", "source"]
    out = pd.DataFrame(columns=cols).rename_axis("id")
    for f in frames:
        if f is None or not len(f):
            continue
        f = f.reindex(columns=cols)
        if len(out):
            inv = out.involvement.reindex(f.index)
            f["involvement"] = f.involvement.where(f.involvement.notna(), inv)
            out = pd.concat([out.drop(f.index, errors="ignore"), f])
        else:
            out = f
    return out


def viewer_scores_path(set_name: str, run: str) -> Path:
    return cache_dir() / "scores" / set_name / f"{run}.parquet"


def _score_sources(set_name: str, run: str) -> list[tuple[Path, str, str]]:
    """(path, aggregation, label) of every file that can hold the run's doc scores for the set, in merge order."""
    info = sets.available()[set_name]
    out = []
    if info.scores:
        d = runs_dir() / "scores" / info.scores
        out.append(
            (
                d / f"authentic-{run}.parquet",
                "first512",
                f"scores/{info.scores}/authentic-{run}",
            )
        )
        if set_name == "val":
            check = runs_dir() / f"check-{run.replace('-', '')}" / "mlx-win.parquet"
            out.append((check, "max", f"{check.parent.name}/mlx-win"))
        out.append(
            (
                d / f"authentic-{run}-win.parquet",
                "max",
                f"scores/{info.scores}/authentic-{run}-win",
            )
        )
    if set_name == "ext-val":
        best = runs_dir() / "models" / run / "best.json"
        if best.exists():
            step = json.loads(best.read_text()).get("step")
            p = runs_dir() / "models" / run / "preds" / f"ext-step{step:05d}.parquet"
            out.append((p, "first512", f"models/{run}/preds/{p.name}"))
    out.append((viewer_scores_path(set_name, run), "max", VIEWER_SOURCE))
    return out


_scores: dict[tuple[str, str], tuple[tuple, pd.DataFrame]] = {}


def doc_scores(set_name: str, run: str) -> pd.DataFrame:
    """id -> p_ai (raw), involvement, agg ("max" or "first512"), source. Re-read when any source changes."""
    src = _score_sources(set_name, run)
    stamp = tuple(_mtime(p) for p, _, _ in src)
    key = (set_name, run)
    with _lock:
        hit = _scores.get(key)
        if hit and hit[0] == stamp:
            return hit[1]
    df = _merge([_read(p, agg, label) for p, agg, label in src])
    with _lock:
        _scores[key] = (stamp, df)
    return df


# ------------------------------------------------------------------------------------ operating points


@dataclass(frozen=True)
class OperatingPoint:
    kind: str  # "bands", "threshold" or "none"
    description: str
    calibration: object | None = None  # server.calibration.Calibration
    threshold: float | None = None


_ops: dict[str, tuple[float, OperatingPoint]] = {}


def operating_point(run: str) -> OperatingPoint:
    """The run's bands, else its 1%-FPR threshold. Re-read when calibration.json appears or changes."""
    path = runs_dir() / "models" / run / "calibration.json"
    stamp = _mtime(path)
    hit = _ops.get(run)
    if hit and hit[0] == stamp:
        return hit[1]
    op = _operating_point(run, path)
    _ops[run] = (stamp, op)
    return op


def _operating_point(run: str, path: Path) -> OperatingPoint:
    from authentic.server import calibration as cal
    from authentic.server.thresholds import THRESHOLDS

    if path.exists():
        # the server's window and stride (train.MAX_TOKENS, train.windows' default), without importing MLX
        c = cal.load(path, 512, 384)
        edges = ", ".join(str(b.min_words) for b in c.buckets)
        return OperatingPoint(
            "bands",
            f"calibrated bands from {path.name} (buckets from {edges} words; at most {c.alpha_human:.0%} of val "
            f"humans flagged, {c.alpha_ai:.0%} of val AI called human)",
            calibration=c,
        )
    if run in THRESHOLDS:
        t = THRESHOLDS[run]
        return OperatingPoint(
            "threshold",
            f"stored 1%-FPR threshold {t.threshold:.4f} (max over windows)",
            threshold=t.threshold,
        )
    from authentic.model.calibration import upper_threshold

    v = sets.load("val")
    s = doc_scores("val", run)
    hum = s.p_ai.reindex(v.id[v.label == 0]).dropna()
    if len(hum) < 1000:
        return OperatingPoint(
            "none", "no bands, no stored threshold, too few scored val humans"
        )
    t = upper_threshold(hum.to_numpy(), 0.01)
    aggs = ", ".join(sorted(s["agg"].reindex(hum.index).dropna().unique()))
    return OperatingPoint(
        "threshold",
        f"1%-FPR threshold {t:.4f}, computed here from {len(hum)} val humans ({aggs})",
        threshold=t,
    )


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p) - math.log1p(-p)


def _strength(p: float, edge: float) -> str:
    d = abs(_logit(p) - _logit(edge))
    return "weak" if d < 1 else "moderate" if d < 2.5 else "strong"


def _missing(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def badge(
    run: str, p_raw: float | None, involvement: float | None, n_words: int
) -> dict:
    """The run's verdict for one text, as the server gives it (`authentic.server.backends.Scorer`)."""
    from authentic.server.verdict import MIXED_INVOLVEMENT

    op = operating_point(run)
    inv = None if _missing(involvement) else involvement
    out = {
        "verdict": "not_enough_signal",
        "strength": None,
        "p_ai": None,
        "p_raw": p_raw,
        "involvement": inv,
        "bucket": None,
        "edges": None,
    }
    if _missing(p_raw) or op.kind == "none":
        out["verdict"] = "unscored"
        return out
    if n_words < MIN_WORDS:
        return out
    mixed = inv is not None and inv < MIXED_INVOLVEMENT
    if op.kind == "bands":
        k = op.calibration.bucket(n_words)
        if k is None:
            return out
        p = k.scale(p_raw)
        band = k.band(p)
        out.update(
            p_ai=p, bucket=[k.min_words, k.max_words], edges=[k.human_below, k.ai_above]
        )
        if band == "ai":
            out.update(
                verdict="mixed" if mixed else "ai", strength=_strength(p, k.ai_above)
            )
        elif band == "human":
            out.update(verdict="human", strength=_strength(p, k.human_below))
        else:
            out["verdict"] = "unsure"
        return out
    t = op.threshold
    out.update(p_ai=p_raw, edges=[t, t], strength=_strength(p_raw, t))
    out["verdict"] = "human" if p_raw <= t else ("mixed" if mixed else "ai")
    return out


def outcome(label: int, verdict: str) -> str:
    """fp, fn, unsure, short, unscored or ok."""
    if verdict in ("ai", "mixed"):
        return "fp" if label == 0 else "ok"
    if verdict == "human":
        return "fn" if label == 1 else "ok"
    return {"unsure": "unsure", "not_enough_signal": "short"}.get(verdict, "unscored")


_verdicts: dict[tuple[str, str], tuple[int, OperatingPoint, pd.DataFrame]] = {}


def verdicts(set_name: str, run: str) -> pd.DataFrame:
    """Per example of the set: verdict, tone and outcome under the run's operating point (for filtering)."""
    key = (set_name, run)
    s_all = doc_scores(set_name, run)
    op = operating_point(run)
    with _lock:
        hit = _verdicts.get(key)
        if hit and hit[0] == id(s_all) and hit[1] is op:
            return hit[2]
    df = sets.load(set_name)
    s = s_all.reindex(df.id)
    p, inv = s.p_ai.to_numpy(), s.involvement.to_numpy()
    rows = []
    for k, (n, lab) in enumerate(zip(df.n_words, df.label)):
        pk = None if pd.isna(p[k]) else float(p[k])
        ik = None if pd.isna(inv[k]) else float(inv[k])
        v = badge(run, pk, ik, int(n))["verdict"]
        rows.append((v, TONE.get(v, "none"), outcome(int(lab), v)))
    out = pd.DataFrame(rows, columns=["verdict", "tone", "outcome"], index=df.id)
    with _lock:
        _verdicts[key] = (id(s_all), op, out)
    return out


# ------------------------------------------------------------------------------------- token-head output


def viewer_spans_path(set_name: str, run: str) -> Path:
    return cache_dir() / "spans" / set_name / f"{run}.pkl"


_pickles: dict[Path, tuple[float, dict]] = {}


def read_pickle(path: Path) -> dict:
    """A pickled dict, cached until the file changes; {} when there is none."""
    stamp = _mtime(path)
    with _lock:
        hit = _pickles.get(path)
        if hit and hit[0] == stamp:
            return hit[1]
    data = pickle.loads(path.read_bytes()) if stamp else {}
    with _lock:
        _pickles[path] = (stamp, data)
    return data


def viewer_spans(set_name: str, run: str) -> dict:
    """id -> {"spans": [...], "words": [[start, end, p_assisted, p_generated], ...]} scored by the viewer."""
    return read_pickle(viewer_spans_path(set_name, run))


def span_caches(set_name: str, run: str) -> list[Path]:
    d = runs_dir() / "spans"
    return {
        "val": [
            d / f"authentic-{run}.val-splice.tokens.pkl",
            d / f"authentic-{run}.val-polish.pkl",
        ],
        "test-splice": [d / f"authentic-{run}.test-splice.tokens.pkl"],
        "aitdna": [d / f"authentic-{run}.tokens.pkl"],
    }.get(set_name, [])


def cache_key(set_name: str, r) -> str:
    return str(r.doc_id) if set_name == "aitdna" else str(r.id)


@functools.cache
def normalizers(run: str) -> list:
    """The run's inference normalizer first (what the server uses), then its training one (what older span caches
    were scored on)."""
    from authentic.data.canonical import INFERENCE, NORMALIZERS

    v = config(run).get("normalize", "none")
    return [f for f in (INFERENCE.get(v), NORMALIZERS[v]) if f is not None]


def word_view(raw: str, normalize, tok_probs: np.ndarray, offsets: np.ndarray) -> dict:
    """Token-head output on `normalize(raw)` -> per raw word: the server's spans and the class probabilities."""
    from authentic.eval.spans import align_words
    from authentic.server.backends import raw_word_probs
    from authentic.server.verdict import spans_from_word_probs, word_offsets

    words = word_offsets(raw)
    _, norm_words, to_raw = align_words(raw, words, normalize)
    probs = raw_word_probs(
        len(words), norm_words, to_raw, tok_probs, offsets[:, 0], offsets[:, 1]
    )
    spans = [s.model_dump() for s in spans_from_word_probs(raw, words, probs)]
    heat = [
        [a, b, None, None]
        if np.isnan(p).any()
        else [a, b, round(float(p[1]), 3), round(float(p[2]), 3)]
        for (a, b), p in zip(words, probs)
    ]
    return {"spans": spans, "words": heat}


def token_view(set_name: str, run: str, r) -> tuple[dict | None, str | None]:
    """({"spans", "words"} for the text as shown, where it came from), or (None, None) when nothing has it."""
    mine = viewer_spans(set_name, run).get(str(r.id))
    if mine is not None:
        return mine, "viewer"
    key = cache_key(set_name, r)
    for path in span_caches(set_name, run):
        st = read_pickle(path).get(key)
        if st is None:
            continue
        offsets = (
            st["offsets"]
            if "offsets" in st
            else np.stack([st["start"], st["end"]], axis=1)
        )
        for norm in normalizers(run):
            if norm(r.text) == st["text"]:
                return word_view(
                    r.text, norm, st["probs"], offsets
                ), f"spans/{path.name}"
        return None, f"spans/{path.name} has this id, but for a different text"
    return None, None


def span_ids(set_name: str, run: str) -> set[str]:
    """Ids of the set's examples that have token-head output for the run."""
    df = sets.load(set_name)
    have: set[str] = set()
    for p in span_caches(set_name, run):
        have |= set(read_pickle(p))
    if set_name == "aitdna":
        have = set(df.id[df.doc_id.isin(have)])
    return have | set(viewer_spans(set_name, run))


def coverage(set_name: str, run: str) -> dict:
    df = sets.load(set_name)
    s = doc_scores(set_name, run)
    by = s.reindex(df.id)["agg"].value_counts().to_dict()
    return {
        "docs": int(df.id.isin(s.index).sum()),
        "of": len(df),
        "agg": {str(k): int(v) for k, v in by.items()},
        "spans": int(df.id.isin(span_ids(set_name, run)).sum()),
        "operating_point": operating_point(run).description,
    }
