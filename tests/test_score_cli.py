"""`authentic-score`: scoring files from the command line, with the stub backend (no model, no GPU)."""

import io
import json
from pathlib import Path

import pytest
from test_server import long_text  # tests/ is on sys.path under pytest

from authentic import score as S
from authentic.server import backends as B
from authentic.server.schema import MAX_CHARS, ScoreItem, ScoreResult


@pytest.fixture
def files(tmp_path):
    paths = {}
    for i in range(3):
        paths[f"doc{i}"] = tmp_path / f"doc{i}.txt"
        paths[f"doc{i}"].write_text(long_text(i))
    paths["short"] = tmp_path / "short.txt"
    paths["short"].write_text("Too short to score.")
    return {k: str(v) for k, v in paths.items()}


def run(capsys, *argv):
    code = S.main(["--backend", "stub", *argv])
    out, err = capsys.readouterr()
    return code, out, err


def test_one_line_per_file_named_first_in_order(capsys, files):
    names = [files["doc0"], files["short"], files["doc1"]]
    code, out, _ = run(capsys, *names)
    lines = out.splitlines()
    assert code == 0
    assert lines[0].split("\t") == list(S.COLUMNS)
    rows = [line.split("\t") for line in lines[1:]]
    assert [r[0] for r in rows] == names
    assert all(len(r) == len(S.COLUMNS) for r in rows)
    assert rows[1][1:] == ["not_enough_signal", "", "", "4"]
    assert rows[0][1] in {"ai", "mixed", "unsure", "human"}
    assert 0 <= float(rows[0][2]) <= 1


def test_same_verdicts_as_the_server(capsys, files):
    names = [files["doc0"], files["doc1"], files["doc2"]]
    _, out, _ = run(capsys, "--no-header", *names)
    expected = B.Scorer(B.StubBackend(latency_ms=0)).score(
        [ScoreItem(id=n, text=Path(n).read_text()) for n in names]
    )
    assert out.splitlines() == [S.tsv_row(r) for r in expected]


def test_jsonl_is_the_score_format_with_spans(capsys, files):
    _, out, _ = run(capsys, "--jsonl", files["doc0"], files["short"])
    results = [ScoreResult.model_validate_json(line) for line in out.splitlines()]
    assert [r.id for r in results] == [files["doc0"], files["short"]]
    assert results[0].spans and not results[1].spans
    _, out, _ = run(capsys, "--jsonl", "--no-spans", files["doc0"])
    assert json.loads(out)["spans"] == []


def test_model_loads_once_and_scores_in_batches(capsys, files, monkeypatch):
    loads, calls = [], []

    class CountingBackend(B.StubBackend):
        def __init__(self, *a, **k):
            loads.append(1)
            super().__init__(latency_ms=0)

        def score_texts(self, texts, spans=True):
            calls.append((len(texts), spans))
            return super().score_texts(texts, spans)

    monkeypatch.setattr(B, "V1Backend", CountingBackend)
    names = [files[f"doc{i}"] for i in range(3)] * 3
    assert S.main(["--batch", "4", "--no-header", *names]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 9
    assert loads == [1]
    assert calls == [
        (4, False),
        (4, False),
        (1, False),
    ]  # tab-separated output needs no spans


def test_unreadable_files_are_skipped_and_reported(capsys, files, tmp_path):
    binary = tmp_path / "doc.bin"
    binary.write_bytes(b"\xff\xfe\x00 not text \x80\x81")
    missing = str(tmp_path / "missing.txt")
    code, out, err = run(capsys, "--no-header", missing, str(binary), files["doc0"])
    assert code == 1
    assert [line.split("\t")[0] for line in out.splitlines()] == [files["doc0"]]
    assert f"skipped {missing}: No such file or directory" in err
    assert f"skipped {binary}: not UTF-8 text" in err
    code, _, err = run(capsys, str(tmp_path))
    assert code == 1 and f"skipped {tmp_path}:" in err


def test_stdin_and_byte_order_mark(capsys, files, tmp_path, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO(long_text(0)))
    _, out, _ = run(capsys, "--no-header", "-")
    (row,) = out.splitlines()
    bom = tmp_path / "bom.txt"
    bom.write_bytes("﻿".encode() + long_text(0).encode())
    _, out2, _ = run(capsys, "--no-header", str(bom))
    # the mark is dropped, so the same text scores the same
    assert row.split("\t")[1:] == out2.rstrip("\n").split("\t")[1:]
    with pytest.raises(SystemExit):
        S.main(["--backend", "stub", "-", "-"])


def test_no_size_limit_per_file(capsys, tmp_path):
    big = tmp_path / "big.txt"
    big.write_text((long_text(0) + "\n\n") * (MAX_CHARS // len(long_text(0)) + 2))
    assert big.stat().st_size > MAX_CHARS
    code, out, _ = run(capsys, "--no-header", str(big))
    assert code == 0 and out.split("\t")[1] != "not_enough_signal"


def test_v1_backend_skips_the_token_head_without_spans(monkeypatch):
    pytest.importorskip("mlx.core")
    from authentic.model import train

    class FakeDetector:
        model = tokenizer = None

        def normalize(self, t):
            return t

        def score(self, texts):
            return {"p_ai": [0.9] * len(texts), "involvement": [0.8] * len(texts)}

    def no_token_head(*a, **k):
        raise AssertionError("the token head ran")

    monkeypatch.setattr(train, "predict_tokens", no_token_head)
    b = object.__new__(B.V1Backend)
    b.det = FakeDetector()
    assert b._score(["one", "two"], spans=False) == [(0.9, 0.8, []), (0.9, 0.8, [])]
    with pytest.raises(AssertionError, match="token head"):
        b._score(["one"])


def test_the_command_counts_as_a_gpu_job():
    for cmd in (
        ".venv/bin/python .venv/bin/authentic-score a.txt",
        "python -m authentic.score a.txt",
    ):
        assert any(job in cmd for job in B.GPU_JOBS)
