"""The /score server: stub backend, response schema, privacy rules, GPU guard, calibrated bands, and offset
mapping."""

import json
import re
import subprocess

import numpy as np
import pytest
from fastapi.testclient import TestClient

from authentic.data.canonical import canonical2
from authentic.server import backends as B
from authentic.server import calibration as cal
from authentic.server.app import create_app
from authentic.server.schema import MAX_ITEMS, MIN_WORDS, ScoreItem, ScoreResponse
from authentic.server.thresholds import (
    THRESHOLDS,
    StoredThreshold,
    ThresholdMismatch,
    check_matches,
)
from authentic.server.verdict import (
    band_verdict,
    sentence_ids,
    sentence_vote,
    smooth,
    spans_from_word_probs,
    strength,
    verdict,
    word_offsets,
)

# Synthetic text written for these tests.
SENTENCES = [
    "Our team spent the spring rebuilding the scheduling tool that field crews use every morning.",
    "The old version made people tap through four screens to log a single visit, so most of them gave up.",
    "We sat with six crews for a week and wrote down every place they hesitated.",
    "The new flow fits on one screen, and logging a visit now takes about ten seconds.",
    "Nobody asked for the offline mode, but it turned out to matter more than anything else we built.",
    "Next quarter we want to bring the same approach to the billing screens, which are worse.",
    "If you have opinions about those screens, my door is open and the coffee is fresh!",
]


def long_text(k: int = 0) -> str:
    return " ".join(SENTENCES[k:] + SENTENCES[:k]) + "\n\nThanks for reading."


EXT = "chrome-extension://" + "a" * 32


@pytest.fixture
def client():
    return TestClient(create_app(B.Scorer(B.StubBackend(latency_ms=0))))


# ----------------------------------------------------------------------------------------------- stub


def test_stub_is_deterministic_and_varies_with_text():
    s = B.Scorer(B.StubBackend(latency_ms=0))
    a = s.score([ScoreItem(id="x", text=long_text(0))])[0]
    b = s.score([ScoreItem(id="y", text=long_text(0))])[0]
    assert a.model_dump(exclude={"id"}) == b.model_dump(exclude={"id"})
    verdicts = {
        s.score([ScoreItem(id="z", text=long_text(0) + f" Note {i}.")])[0].verdict
        for i in range(40)
    }
    assert verdicts == {"ai", "mixed", "unsure", "human"}


@pytest.mark.parametrize("i", range(30))
def test_stub_spans_follow_sentences_and_tile_the_words(i):
    text = long_text(i % 7) + f" Footnote {i}."
    r = B.Scorer(B.StubBackend(latency_ms=0)).score([ScoreItem(id="x", text=text)])[0]
    words = word_offsets(text)
    starts = {a for a, _ in words}
    ends = {b for _, b in words}
    prev_end = 0
    for sp in r.spans:
        assert (
            sp.start in starts
            and sp.end in ends
            and prev_end <= sp.start < sp.end <= len(text)
        )
        prev_end = sp.end
        # a span ends at a sentence end (or the text's end), never mid-sentence
        assert re.search(r"[.!?]$", text[: sp.end]) or sp.end == len(text)
    covered = sum(
        1 for a, b in words if any(sp.start <= a and b <= sp.end for sp in r.spans)
    )
    assert covered == len(words)
    for x, y in zip(r.spans, r.spans[1:]):
        assert x.cls != y.cls


def test_band_rules_hold_on_stub_output():
    s = B.Scorer(B.StubBackend(latency_ms=0))
    for i in range(60):
        r = s.score([ScoreItem(id="x", text=long_text(i % 7) + f" Item {i}.")])[0]
        op = r.operating_point
        hi, lo = op.threshold, op.human_below
        assert (op.temperature, op.bucket_min_words, op.calibrated) == (1.0, 75, False)
        band = "ai" if r.p_ai > hi else "human" if r.p_ai < lo else "unsure"
        assert r.verdict == band_verdict(band, r.involvement)
        assert r.strength == (
            None if band == "unsure" else strength(r.p_ai, hi if band == "ai" else lo)
        )


def test_not_enough_signal_under_75_words_and_for_empty_text():
    s = B.Scorer(B.StubBackend(latency_ms=0))
    words = long_text().split()
    short = " ".join(words[: MIN_WORDS - 1])
    exact = " ".join(words[:MIN_WORDS])
    rs = s.score(
        [
            ScoreItem(id="e", text=""),
            ScoreItem(id="s", text=short),
            ScoreItem(id="ok", text=exact),
        ]
    )
    assert [r.verdict for r in rs[:2]] == ["not_enough_signal"] * 2
    assert all(
        r.p_ai is None
        and r.involvement is None
        and r.strength is None
        and r.spans == []
        for r in rs[:2]
    )
    assert rs[2].verdict != "not_enough_signal" and rs[2].n_words == MIN_WORDS


def test_verdict_and_strength_rules():
    assert verdict(0.5, 0.9, 0.6) == "human"
    assert verdict(0.6, 0.9, 0.6) == "human"  # at the threshold is not above it
    assert verdict(0.7, 0.9, 0.6) == "ai"
    assert verdict(0.7, 0.2, 0.6) == "mixed"
    assert (
        strength(0.61, 0.6) == "weak"
        and strength(0.9, 0.6) == "moderate"
        and strength(0.999, 0.6) == "strong"
    )


# --------------------------------------------------------------------------------------- schema and app


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() | {} == {
        "status": "ok",
        "backend": "stub",
        "model": "authentic-stub",
        "version": "stub-1",
        "min_words": 75,
        "max_items": MAX_ITEMS,
        "max_chars": 40000,
    }


def test_score_response_schema(client):
    items = [
        {"id": "p1", "text": long_text(1)},
        {"id": "p2", "text": "Short reply."},
        {"id": "p3", "text": ""},
    ]
    r = client.post("/score", json={"items": items})
    assert r.status_code == 200
    body = ScoreResponse.model_validate(r.json())
    assert [x.id for x in body.results] == ["p1", "p2", "p3"]
    assert body.backend == "stub" and body.model == "authentic-stub"
    first = r.json()["results"][0]
    assert set(first) == {
        "id",
        "verdict",
        "strength",
        "p_ai",
        "involvement",
        "operating_point",
        "spans",
        "n_words",
        "model",
        "version",
    }
    assert first["operating_point"] == {
        "threshold": 0.62,
        "fpr": 0.01,
        "human_below": 0.38,
        "fnr": 0.05,
        "temperature": 1.0,
        "bucket_min_words": 75,
        "bucket_max_words": None,
        "aggregation": None,
        "calibrated": False,
    }
    assert set(first["spans"][0]) == {"start", "end", "cls", "confidence"}


def test_oversized_batch_is_rejected_without_echoing_text(client):
    secret = "confidential-phrase-" + "x" * 10
    r = client.post(
        "/score",
        json={"items": [{"id": str(i), "text": secret} for i in range(MAX_ITEMS + 1)]},
    )
    assert r.status_code == 422 and secret not in r.text


def test_origins(client):
    assert (
        client.post("/score", json={"items": []}, headers={"Origin": EXT}).headers[
            "access-control-allow-origin"
        ]
        == EXT
    )
    pre = client.options(
        "/score",
        headers={
            "Origin": EXT,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert pre.status_code == 200 and pre.headers["access-control-allow-origin"] == EXT
    for bad in (
        "https://www.linkedin.com",
        "http://127.0.0.1:8000",
        "null",
        "chrome-extension://short",
    ):
        assert (
            client.post(
                "/score", json={"items": []}, headers={"Origin": bad}
            ).status_code
            == 403
        )


def test_pinned_extension_id():
    c = TestClient(
        create_app(B.Scorer(B.StubBackend(latency_ms=0)), extension_id="b" * 32)
    )
    assert (
        c.get(
            "/health", headers={"Origin": "chrome-extension://" + "b" * 32}
        ).status_code
        == 200
    )
    assert c.get("/health", headers={"Origin": EXT}).status_code == 403


def test_text_is_never_logged(client, caplog):
    caplog.set_level("DEBUG")
    client.post("/score", json={"items": [{"id": "p", "text": long_text(2)}]})
    assert SENTENCES[0] not in caplog.text


def test_server_binds_localhost_only():
    from authentic.server import __main__ as main

    assert main.HOST == "127.0.0.1"
    assert "--host" not in main.main.__code__.co_consts


# -------------------------------------------------------------------------------------------- GPU guard


def _pgrep(stdout: str):
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(
            cmd, 0 if stdout else 1, stdout=stdout, stderr=""
        )

    return run, calls


def test_gpu_guard_blocks_on_training_or_scoring_jobs():
    run, calls = _pgrep("4242 python -m authentic.model.train --name v1-d\n")
    with pytest.raises(B.GPUBusy, match="authentic.model.train"):
        B.guard_gpu(run)
    assert calls[0][:2] == ["pgrep", "-fl"]
    for job in B.GPU_JOBS:
        assert re.search(calls[0][2], f"python -m {job} --x")
    assert not re.search(calls[0][2], "python -m authentic.server --backend v1")


def test_gpu_guard_passes_when_idle_and_ignores_itself():
    import os

    B.guard_gpu(_pgrep("")[0])
    B.guard_gpu(_pgrep(f"{os.getpid()} python -m authentic.eval.spans\n")[0])


def test_v1_backend_refuses_before_loading_when_gpu_busy(tmp_path, monkeypatch):
    import authentic

    run_dir = tmp_path / "models" / "v1-x"
    run_dir.mkdir(parents=True)
    (run_dir / "weights.safetensors").write_bytes(b"")
    monkeypatch.setattr(authentic, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(
        B.subprocess, "run", _pgrep("77 python -m authentic.eval.run\n")[0]
    )
    with pytest.raises(B.GPUBusy):
        B.V1Backend("v1-x", threshold=THRESHOLDS["v1-c"])


def test_v1_backend_needs_local_weights(tmp_path, monkeypatch):
    import authentic

    monkeypatch.setattr(authentic, "RUNS_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="runs/ is local-only"):
        B.V1Backend("v1-missing", threshold=THRESHOLDS["v1-c"])


def test_v1_backend_root_points_at_another_checkout(tmp_path, monkeypatch):
    import authentic

    (tmp_path / "runs" / "models" / "v1-x").mkdir(parents=True)
    (tmp_path / "runs" / "models" / "v1-x" / "weights.safetensors").write_bytes(b"")
    monkeypatch.setattr(authentic, "RUNS_DIR", authentic.RUNS_DIR)
    monkeypatch.setattr(authentic, "DATA_DIR", authentic.DATA_DIR)
    monkeypatch.setattr(B.subprocess, "run", _pgrep("77 python -m post_scores\n")[0])
    with pytest.raises(
        B.GPUBusy
    ):  # found the weights under --root, then stopped at the guard
        B.V1Backend("v1-x", threshold=THRESHOLDS["v1-c"], root=tmp_path)
    assert authentic.RUNS_DIR == tmp_path / "runs"


def test_v1_backend_loads_and_scores_on_one_thread(tmp_path, monkeypatch):
    """MLX streams belong to the thread that made them, and the server calls the backend from its worker
    threads: the first real run failed with "There is no Stream(cpu, 0) in current thread"."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import authentic
    from authentic.detectors import authentic_mlx
    from authentic.model import train

    run_dir = tmp_path / "runs" / "models" / "v1-x"
    run_dir.mkdir(parents=True)
    (run_dir / "weights.safetensors").write_bytes(b"")
    (run_dir / "config.json").write_text("{}")
    for mod, name in (
        (authentic, "RUNS_DIR"),
        (authentic, "DATA_DIR"),
        (train, "RUNS"),
    ):
        monkeypatch.setattr(mod, name, getattr(mod, name))
    seen = {}

    class FakeDetector:
        def __init__(self, *a, **k):
            seen["load"] = threading.get_ident()

    def fake_score(self, texts):
        seen.setdefault("score", set()).add(threading.get_ident())
        return [(0.5, 0.5, []) for _ in texts]

    monkeypatch.setattr(authentic_mlx, "AuthenticMLX", FakeDetector)
    monkeypatch.setattr(B.V1Backend, "_score", fake_score)
    b = B.V1Backend(
        "v1-x", threshold=THRESHOLDS["v1-c"], check_gpu=False, root=tmp_path
    )
    with ThreadPoolExecutor(4) as pool:  # like the server's request threads
        assert all(
            r == [(0.5, 0.5, [])]
            for r in pool.map(lambda t: b.score_texts([t]), ["a", "b", "c", "d"])
        )
    assert seen["load"] != threading.get_ident()
    assert seen["score"] == {seen["load"]}


# ------------------------------------------------------------------------------------------ thresholds


def test_v1c_threshold_is_the_max_over_windows_one_with_its_source():
    t = THRESHOLDS["v1-c"]
    assert t.threshold == 0.9880298972129822 and t.fpr == 0.01 and t.n_val == 4166
    assert (t.aggregation, t.window, t.stride) == ("max", 512, 384)
    assert "4,166 validation texts" in t.source


def test_v1f_threshold_is_the_max_over_windows_one_on_all_validation_humans():
    t = THRESHOLDS["v1-f"]
    assert t.threshold == 0.9688930511474609 and t.fpr == 0.01 and t.n_val == 2292
    assert (t.aggregation, t.window, t.stride) == ("max", 512, 384)
    assert "authentic-v1-f-win" in t.source and "2,292 validation humans" in t.source


def test_v1j_threshold_is_the_max_over_windows_one_on_all_validation_humans():
    t = THRESHOLDS["v1-j"]
    assert t.threshold == 0.9850917458534241 and t.fpr == 0.01 and t.n_val == 2292
    assert (t.aggregation, t.window, t.stride) == ("max", 512, 384)
    assert "authentic-v1-j" in t.source and "2,292 validation humans" in t.source


def test_the_server_defaults_to_v1j():
    import inspect

    from authentic.server.__main__ import main

    assert inspect.signature(B.V1Backend).parameters["run"].default == "v1-j"
    assert '"--run", default="v1-j"' in inspect.getsource(main)


def test_stored_thresholds_match_how_the_v1_backend_scores():
    assert B.backend_windows() == (
        512,
        384,
    )  # train.MAX_TOKENS and train.windows' default stride
    for t in THRESHOLDS.values():
        check_matches(t, B.V1Backend.aggregation, *B.backend_windows())


def _override(**kw):
    base = {
        "threshold": 0.98,
        "fpr": 0.01,
        "aggregation": "max",
        "window": 512,
        "stride": 384,
        "n_val": 0,
        "source": "test",
    }
    return StoredThreshold(**(base | kw))


@pytest.mark.parametrize(
    "bad",
    [{"aggregation": "first512"}, {"stride": 256}, {"window": 1024}],
    ids=["first512", "stride", "window"],
)
def test_v1_backend_refuses_a_threshold_set_on_other_aggregation(bad, monkeypatch):
    monkeypatch.setattr(B.subprocess, "run", _pgrep("")[0])
    with pytest.raises(ThresholdMismatch, match="would not be 1%"):
        B.V1Backend("v1-c", threshold=_override(**bad))


def test_v1_backend_refuses_a_run_without_a_stored_threshold():
    with pytest.raises(ThresholdMismatch, match="no stored threshold for v1-z"):
        B.V1Backend("v1-z")


def test_v1_operating_point_reaches_the_response():
    class Fake:
        name, model, version = "v1", "authentic-v1-c", "test"
        operating_point = THRESHOLDS["v1-c"]
        threshold = operating_point.threshold

        def score_texts(self, texts):
            return [(0.995, 0.9, []) for _ in texts]

    r = B.Scorer(Fake()).score([ScoreItem(id="x", text=long_text())])[0]
    assert r.operating_point.model_dump() == {
        "threshold": 0.9880298972129822,
        "fpr": 0.01,
        "human_below": None,
        "fnr": None,
        "temperature": None,
        "bucket_min_words": None,
        "bucket_max_words": None,
        "aggregation": "max",
        "calibrated": False,
    }
    assert r.verdict == "ai"


# ------------------------------------------------------------------------------------------------ bands

# The shape authentic.model.fit_calibration writes; made-up numbers.
CALIBRATION = {
    "run": "v1-x",
    "procedure": "authentic.model.fit_calibration --run v1-x",
    "alpha_human": 0.01,
    "alpha_ai": 0.05,
    "aggregation": {
        "250": "max over 512-token windows, stride 384",
        "else": "first N words, one window",
    },
    "buckets": [
        {"min_words": 100, "temperature": 1.5, "ai_above": 0.92, "human_below": 0.18},
        {"min_words": 75, "temperature": 2.0, "ai_above": 0.9, "human_below": 0.2},
        {"min_words": 250, "temperature": 1.25, "ai_above": 0.85, "human_below": 0.45},
    ],
}


def _calibration(tmp_path, **kw):
    f = tmp_path / "calibration.json"
    f.write_text(json.dumps(CALIBRATION | kw))
    return f


def test_bands_load_and_pick_the_largest_bucket_at_most_the_word_count(tmp_path):
    c = cal.load(_calibration(tmp_path), 512, 384)
    assert (c.alpha_human, c.alpha_ai, c.calibrated, c.source) == (
        0.01,
        0.05,
        True,
        "authentic.model.fit_calibration --run v1-x",
    )
    assert [(k.min_words, k.max_words) for k in c.buckets] == [
        (75, 99),
        (100, 249),
        (250, None),
    ]
    picks = {
        n: (k.min_words if (k := c.bucket(n)) else None)
        for n in (0, 74, 75, 99, 100, 249, 250, 10_000)
    }
    assert picks == {
        0: None,
        74: None,
        75: 75,
        99: 75,
        100: 100,
        249: 100,
        250: 250,
        10_000: 250,
    }


def test_bands_scale_then_decide_on_the_scaled_score(tmp_path):
    k = cal.load(_calibration(tmp_path), 512, 384).bucket(80)  # temperature 2
    assert k.scale(0.5) == pytest.approx(0.5)
    assert k.scale(0.99) == pytest.approx(
        1 / (1 + (1 / 99) ** 0.5)
    )  # sigmoid(logit(0.99) / 2) ~ 0.909
    assert (k.band(0.95), k.band(0.9), k.band(0.5), k.band(0.2), k.band(0.1)) == (
        "ai",
        "unsure",
        "unsure",
        "unsure",
        "human",
    )
    assert band_verdict("ai", 0.9) == "ai" and band_verdict("ai", 0.2) == "mixed"
    assert (
        band_verdict("unsure", 0.9) == "unsure"
        and band_verdict("human", 0.9) == "human"
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"aggregation": {"250": "max over 512-token windows, stride 256"}},
        {"aggregation": {"250": "first 512 tokens"}},
        {"aggregation": {}},
    ],
    ids=["stride", "first512", "missing"],
)
def test_bands_fitted_on_other_aggregation_are_refused(tmp_path, bad):
    with pytest.raises(cal.CalibrationMismatch, match="bands fitted on"):
        cal.load(_calibration(tmp_path, **bad), 512, 384)


@pytest.mark.parametrize(
    "bucket",
    [{"human_below": 0.95}, {"ai_above": float("inf")}, {"temperature": 0}],
    ids=["crossed", "infinite", "temperature"],
)
def test_unusable_bands_are_refused(tmp_path, bucket):
    rows = [CALIBRATION["buckets"][0] | bucket]
    with pytest.raises(cal.CalibrationMismatch, match="unusable bands"):
        cal.load(_calibration(tmp_path, buckets=rows), 512, 384)


def test_shipped_bands_load_when_present():
    import authentic

    for run in ("v1-f", "v1-j"):
        f = authentic.RUNS_DIR / "models" / run / "calibration.json"
        if not f.exists():
            pytest.skip("runs/ is local-only")
        c = cal.load(f, *B.backend_windows())
        assert [k.min_words for k in c.buckets] == [75, 100, 150, 250]


class _Calibrated:
    name, model, version, aggregation = "v1", "authentic-v1-x", "test", "max"

    def __init__(self, c, p):
        self.calibration, self.p, self.seen = c, p, []

    def score_texts(self, texts):
        self.seen += texts
        return [(self.p, 0.9, []) for _ in texts]


def _words(n):
    return " ".join(f"w{i}" for i in range(n))


def test_scorer_reports_scaled_p_and_the_bucket_it_used(tmp_path):
    c = cal.load(_calibration(tmp_path), 512, 384)
    b = _Calibrated(c, 0.98)
    rs = B.Scorer(b).score(
        [ScoreItem(id=str(n), text=_words(n)) for n in (74, 80, 120, 300)]
    )
    # raw 0.98 scales to 0.875 at T 2 (under 0.9: unsure), 0.931 at T 1.5 and 0.957 at T 1.25 (both likely AI)
    assert [r.verdict for r in rs] == ["not_enough_signal", "unsure", "ai", "ai"]
    assert len(b.seen) == 3  # the short one was never scored
    assert [r.p_ai for r in rs[1:]] == [
        round(1 / (1 + (0.02 / 0.98) ** (1 / t)), 4) for t in (2.0, 1.5, 1.25)
    ]
    ops = [r.operating_point for r in rs]
    assert [
        (o.bucket_min_words, o.bucket_max_words, o.temperature) for o in ops[1:]
    ] == [
        (75, 99, 2.0),
        (100, 249, 1.5),
        (250, None, 1.25),
    ]
    assert all(
        o.calibrated and o.fpr == 0.01 and o.fnr == 0.05 and o.aggregation == "max"
        for o in ops
    )
    assert (
        ops[0].bucket_min_words == 75 and rs[0].p_ai is None
    )  # short: the first bucket's point, no scores
    assert rs[1].strength is None and rs[3].strength == strength(rs[3].p_ai, 0.85)


def test_scorer_likely_human_strength_is_measured_from_the_human_edge(tmp_path):
    rs = B.Scorer(_Calibrated(cal.load(_calibration(tmp_path), 512, 384), 0.001)).score(
        [ScoreItem(id="x", text=_words(300))]
    )
    r = rs[0]
    assert r.verdict == "human" and r.strength == strength(r.p_ai, 0.45)


def _v1_run(tmp_path, with_bands=True):
    run_dir = tmp_path / "runs" / "models" / "v1-x"
    run_dir.mkdir(parents=True)
    (run_dir / "weights.safetensors").write_bytes(b"")
    (run_dir / "config.json").write_text("{}")
    if with_bands:
        (run_dir / "calibration.json").write_text(json.dumps(CALIBRATION))
    return run_dir


@pytest.fixture
def fake_v1(monkeypatch):
    import authentic
    from authentic.detectors import authentic_mlx
    from authentic.model import train

    for mod, name in (
        (authentic, "RUNS_DIR"),
        (authentic, "DATA_DIR"),
        (train, "RUNS"),
    ):
        monkeypatch.setattr(mod, name, getattr(mod, name))
    monkeypatch.setattr(authentic_mlx, "AuthenticMLX", lambda *a, **k: None)


def test_v1_backend_uses_the_runs_bands(tmp_path, fake_v1):
    _v1_run(tmp_path)
    b = B.V1Backend("v1-x", check_gpu=False, root=tmp_path)
    assert b.calibration and b.calibration.bucket(120).min_words == 100
    assert (
        b.operating_point is None
        and b.threshold is None
        and b.version.endswith("/windowed-max/bands")
    )


def test_v1_backend_falls_back_to_one_threshold(tmp_path, fake_v1):
    _v1_run(tmp_path)
    b = B.V1Backend(
        "v1-x", threshold=THRESHOLDS["v1-c"], check_gpu=False, root=tmp_path
    )
    assert b.calibration is None and b.threshold == THRESHOLDS["v1-c"].threshold
    with pytest.raises(ThresholdMismatch, match="no stored threshold for v1-x"):
        B.V1Backend("v1-x", check_gpu=False, root=tmp_path, calibrate=False)


def test_v1_backend_refuses_bands_fitted_on_other_aggregation_before_the_gpu(
    tmp_path, fake_v1, monkeypatch
):
    run_dir = _v1_run(tmp_path)
    (run_dir / "calibration.json").write_text(
        json.dumps(CALIBRATION | {"aggregation": {"250": "first 512 tokens"}})
    )
    monkeypatch.setattr(
        B.subprocess, "run", _pgrep("77 python -m authentic.eval.run\n")[0]
    )
    with pytest.raises(cal.CalibrationMismatch):
        B.V1Backend("v1-x", root=tmp_path)


# ------------------------------------------------------------------------------------- offset mapping


def _tokens(norm: str, split_long: bool = True):
    """Word-piece stand-in: words of the normalized text, long words cut in two."""
    out = []
    for m in re.finditer(r"\S+", norm):
        a, b = m.span()
        if split_long and b - a > 6:
            out += [(a, a + 3), (a + 3, b)]
        else:
            out.append((a, b))
    return np.array(out, dtype=np.int64).reshape(-1, 2)


HUMAN_PART = "• We met the “new” vendor on Tuesday — honestly, it went fine.\n"
AI_PART = "In today’s rapidly evolving landscape, leveraging synergies unlocks unprecedented value \U0001f680.\n"
TAIL = "1. Lunch was tacos; everyone stayed late anyway."


@pytest.mark.parametrize("split_long", [False, True])
def test_token_spans_map_back_to_raw_offsets(split_long):
    raw = HUMAN_PART + AI_PART + TAIL
    norm = canonical2(raw)
    assert (
        norm != raw
    )  # normalization moved characters: quotes, dashes, bullets, emoji, case, numbering
    offsets = _tokens(norm, split_long)
    ai_lo, ai_hi = norm.index("in today"), norm.index("value") + len("value")
    probs = np.array(
        [
            [0.05, 0.05, 0.9] if ai_lo <= a < ai_hi else [0.85, 0.1, 0.05]
            for a, _ in offsets
        ]
    )
    spans = B.map_token_spans(raw, canonical2, probs, offsets)
    got = [(sp.cls, raw[sp.start : sp.end]) for sp in spans]
    assert got == [
        ("human", HUMAN_PART.strip()),
        # the rocket emoji has no normalized word, so it takes its neighbour's class
        ("ai_generated", AI_PART.strip()),
        ("human", TAIL),
    ]
    assert spans[1].confidence == pytest.approx(0.9)


def test_token_spans_with_no_tokens():
    assert (
        B.map_token_spans(
            "— •", canonical2, np.zeros((0, 3)), np.zeros((0, 2), np.int64)
        )
        == []
    )


def test_raw_word_probs_averages_normalized_words_per_raw_word():
    # raw word 0 split into two normalized words; raw word 1 unmapped
    norm_words = [(0, 3), (4, 7), (8, 11)]
    to_raw = np.array([0, 0, 2])
    tok = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    starts, ends = np.array([0, 4, 8]), np.array([3, 7, 11])
    p = B.raw_word_probs(3, norm_words, to_raw, tok, starts, ends)
    assert (
        np.allclose(p[0], [0.5, 0.5, 0])
        and np.isnan(p[1]).all()
        and np.allclose(p[2], [0, 0, 1])
    )


def test_smoothing_folds_short_runs_into_longer_neighbours():
    assert smooth([0, 0, 0, 2, 0, 0, 0, 2, 2, 2, 2], 3) == [0] * 7 + [2] * 4
    assert smooth([1, 1], 3) == [1, 1]


def test_sentence_ids_split_after_end_punctuation_and_line_breaks():
    text = (
        "One two. Three \u201cfour!\u201d Five (six?) seven\nEight 3.5 nine\u2026 ten"
    )
    words = word_offsets(text)
    assert sentence_ids(text, words) == [0, 0, 1, 1, 2, 2, 3, 4, 4, 4, 4]
    assert sentence_ids("", []) == []


def test_sentence_vote_averages_each_sentence():
    probs = np.array([[0.9, 0, 0.1], [0.3, 0, 0.7], [0.2, 0, 0.8], [0.6, 0.4, 0]])
    got = sentence_vote(probs, [0, 0, 0, 1])
    assert np.allclose(got[:3], [1.4 / 3, 0, 1.6 / 3])
    assert np.allclose(got[3], [0.6, 0.4, 0])


def test_spans_vote_by_sentence_then_fold():
    text = "Aa bb cc dd. Ee ff gg hh."
    words = word_offsets(text)
    # one word of the first sentence looks AI; the second sentence leans AI on average but not on every word
    probs = np.array(
        [[0.9, 0, 0.1], [0.2, 0, 0.8], [0.9, 0, 0.1], [0.9, 0, 0.1]]
        + [[0.6, 0, 0.4], [0.1, 0, 0.9], [0.1, 0, 0.9], [0.6, 0, 0.4]]
    )
    spans = spans_from_word_probs(text, words, probs, min_run=1)
    assert [(s.cls, text[s.start : s.end]) for s in spans] == [
        ("human", "Aa bb cc dd."),
        ("ai_generated", "Ee ff gg hh."),
    ]
    assert spans[1].confidence == pytest.approx(0.65)
    # a sentence shorter than min_run folds into its longer neighbour
    text = "Aa bb cc dd ee ff. Gg. Hh ii jj kk ll."
    words = word_offsets(text)
    probs = np.array([[0.9, 0, 0.1]] * 6 + [[0.1, 0, 0.9]] + [[0.9, 0, 0.1]] * 5)
    assert [s.cls for s in spans_from_word_probs(text, words, probs, min_run=1)] == [
        "human",
        "ai_generated",
        "human",
    ]
    assert [s.cls for s in spans_from_word_probs(text, words, probs)] == ["human"]
