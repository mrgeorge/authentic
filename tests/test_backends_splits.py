import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from authentic.data import backends, splits, workdocs
from authentic.data.backends import Ledger, Quota, QuotaExhausted


def test_ledger_caps_tokens_and_requests(tmp_path):
    ledger = Ledger(tmp_path / "usage.jsonl")
    q = Quota("t", daily_tokens=100, daily_requests=3)
    ledger.reserve(q, est_tokens=60)
    ledger.record(q, 60, "m")
    with pytest.raises(QuotaExhausted):
        ledger.reserve(q, est_tokens=60)  # 60 + 60 > 100: might not fit, so don't send
    ledger.reserve(q, est_tokens=30)
    ledger.record(q, 1, "m")
    ledger.record(q, 1, "m")
    with pytest.raises(QuotaExhausted):
        ledger.reserve(q, est_tokens=1)  # three requests already today
    assert ledger.used(q) == (62, 3)
    assert ledger.used(q, day="1999-01-01") == (0, 0)


def test_openai_backend_parses_usage(monkeypatch):
    usage = SimpleNamespace(
        input_tokens=10,
        output_tokens=25,
        total_tokens=35,
        output_tokens_details=SimpleNamespace(reasoning_tokens=5),
    )
    resp = SimpleNamespace(
        status="completed", output_text="Hello.", usage=usage, incomplete_details=None
    )
    calls = []
    fake = SimpleNamespace(
        responses=SimpleNamespace(create=lambda **kw: calls.append(kw) or resp)
    )
    monkeypatch.setitem(backends._CLIENTS, "openai", fake)
    out = backends.openai_api(
        "Write it.", "gpt-5.5", max_output_tokens=900, reasoning_effort="low"
    )
    assert out == {
        "raw": "Hello.",
        "usage": {"input_tokens": 10, "output_tokens": 25, "reasoning_tokens": 5},
        "tokens": 35,
    }
    assert (
        calls[0]["reasoning"] == {"effort": "low"}
        and calls[0]["max_output_tokens"] == 900
    )


def test_gemini_daily_quota_stops_run(monkeypatch):
    from google.genai import errors

    def raise_quota(**_):
        raise errors.ClientError(
            429,
            {
                "error": {
                    "code": 429,
                    "message": "Quota exceeded: GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                }
            },
        )

    monkeypatch.setitem(
        backends._CLIENTS,
        "gemini",
        SimpleNamespace(models=SimpleNamespace(generate_content=raise_quota)),
    )
    with pytest.raises(QuotaExhausted):
        backends.gemini_api("Write it.", "gemini-3-flash-preview")


def test_missing_key_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delitem(backends._CLIENTS, "openai", raising=False)
    with pytest.raises(backends.GenerationError, match="OPENAI_API_KEY"):
        backends.openai_api("x", "gpt-5.5")


def test_openai_family_is_test_only():
    assert "gpt-5.5" in workdocs.TEST_GENERATORS
    assert not any(
        workdocs.GENERATORS[g]["family"] == "openai" for g in workdocs.TRAIN_GENERATORS
    )
    # test-pool workflow offsets must not move as generators are added
    assert workdocs.TEST_GENERATORS[:2] == ["claude-opus-5-5", "claude-sonnet-5-5"]


def test_registered_domain_and_inner_id():
    assert splits.registered_domain("https://www.blog.acme.co.uk/about") == "acme.co.uk"
    assert (
        splits.registered_domain("http://missionpeakwine.com/") == "missionpeakwine.com"
    )
    assert splits.inner_id("work:human:<urn:uuid:abc>") == "<urn:uuid:abc>"
    assert splits.inner_id("wild:<urn:uuid:abc>") == "<urn:uuid:abc>"
    assert (
        splits.inner_id("work:human:rfc:0001-private-fields")
        == "rfc:0001-private-fields"
    )
    assert splits.inner_id("work:claude-opus-5-5:enron:12") == "enron:12"


def test_assign_drops_test_leakage(monkeypatch):
    test = pd.DataFrame(
        {
            "src_id": ["<urn:uuid:t1>", "enron:5"],
            "key": ["held out text", "x"],
            "testset": "t",
        }
    )
    monkeypatch.setattr(splits, "test_humans", lambda: test)
    monkeypatch.setattr(splits, "test_domains", lambda _t: {"acme.com"})
    pool = pd.DataFrame(
        {
            "doc_id": [
                "wild:<urn:uuid:t1>",
                "wild:<urn:uuid:a>",
                "wild:<urn:uuid:b>",
                "enron:5",
                "enron:6",
                "wild:<urn:uuid:c>",
            ],
            "text": ["a", "b", "c", "d", "e", "Held  out text"],
            "url": [
                "https://z.org",
                "https://blog.acme.com/x",
                "https://ok.net",
                "",
                "",
                "https://other.org",
            ],
        }
    )
    out = splits.assign(pool)
    assert out.doc_id.tolist() == [
        "wild:<urn:uuid:b>",
        "enron:6",
    ]  # by id, by domain, by id, by text key
    assert set(out.split) <= {"train", "val"}
    assert out.group.tolist() == ["ok.net", "enron:6"]


def _pool(tmp_path, monkeypatch, n=8):
    monkeypatch.setitem(workdocs.POOLS, "train", tmp_path)
    monkeypatch.setattr(backends, "LEDGER", tmp_path / "usage.jsonl")
    # No test-set overlap except for documents whose text says so.
    monkeypatch.setattr(
        workdocs,
        "test_overlap",
        lambda texts: np.array([5 * ("OVERLAP" in t) for t in texts]),
    )
    humans = pd.DataFrame(
        {
            "doc_id": [f"enron:{i}" for i in range(n)],
            "text": [
                f"Human email number {i} about the quarterly numbers." for i in range(n)
            ],
            "kind": workdocs.EMAIL_KIND,
            "n_words": 120,
            "split": "train",
        }
    )
    humans.to_parquet(tmp_path / "humans.parquet")
    brief = {
        "audience": "the team",
        "topic": "Share Q3 numbers.",
        "key_points": ["up 5%"],
        "tone": "plain",
        "notes": "q3 +5%",
    }
    with (tmp_path / "briefs.jsonl").open("w") as f:
        for d in humans.doc_id:
            f.write(json.dumps({"human_doc_id": d, **brief}) + "\n")
    return humans


def test_generate_train_pool_resumes_and_respects_limit(tmp_path, monkeypatch):
    _pool(tmp_path, monkeypatch, n=len(workdocs.TRAIN_GENERATORS) * 8)
    seen = []

    def fake(prompt, model, **kw):
        seen.append(prompt)
        return {
            "raw": "Team, Q3 was up 5%. Contact me at someone@example.com.",
            "usage": {},
            "tokens": 50,
        }

    monkeypatch.setitem(backends.BACKENDS, "mlx", fake)
    monkeypatch.setitem(workdocs.BACKENDS, "mlx", fake)
    workdocs.generate("gemma4-26b", pool="train", limit=3)
    workdocs.generate("gemma4-26b", pool="train", limit=5)  # tops up to 5 total
    rows = [
        json.loads(ln)
        for ln in (tmp_path / "gemma4-26b.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 5 and len({r["human_doc_id"] for r in rows}) == 5
    assert all(r["new_email"] and "someone@example.com" not in r["raw"] for r in rows)
    assigned = workdocs.train_assignments(pd.read_parquet(tmp_path / "humans.parquet"))
    mine = set(assigned[assigned.generator == "gemma4-26b"].doc_id)
    assert {r["human_doc_id"] for r in rows} <= mine


def test_generate_stops_at_quota(tmp_path, monkeypatch):
    _pool(tmp_path, monkeypatch, n=len(workdocs.TRAIN_GENERATORS) * 8)
    fake = lambda prompt, model, **kw: {
        "raw": "Team, Q3 was up 5%.",
        "usage": {},
        "tokens": 1000,
    }
    monkeypatch.setitem(workdocs.BACKENDS, "gemini", fake)
    workdocs.generate(
        "gemini-3.6-flash",
        pool="train",
        quota_overrides={"daily_requests": 2, "rpm": 1000},
    )
    rows = (tmp_path / "gemini-3.6-flash.jsonl").read_text().splitlines()
    assert len(rows) == 2
    assert Ledger(tmp_path / "usage.jsonl").used(backends.QUOTAS["gemini-free"]) == (
        2000,
        2,
    )


def test_polish_prompt_needs_no_brief():
    h = SimpleNamespace(kind="work email", n_words=120, text="Original.")
    assert workdocs.build_prompt("polish", h, None, np.random.default_rng(0)).endswith(
        "Original."
    )


def test_generate_train_pool_skips_test_overlap(tmp_path, monkeypatch):
    humans = _pool(tmp_path, monkeypatch, n=len(workdocs.TRAIN_GENERATORS) * 8)
    humans.loc[humans.index[::2], "text"] = "OVERLAP with a test document"
    humans.to_parquet(tmp_path / "humans.parquet")
    fake = lambda prompt, model, **kw: {
        "raw": "Team, Q3 was up 5%.",
        "usage": {},
        "tokens": 50,
    }
    monkeypatch.setitem(workdocs.BACKENDS, "mlx", fake)
    workdocs.generate("gemma4-26b", pool="train")
    rows = [
        json.loads(ln)
        for ln in (tmp_path / "gemma4-26b.jsonl").read_text().splitlines()
    ]
    overlapping = set(humans.doc_id[humans.text.str.contains("OVERLAP")])
    assert rows and not {r["human_doc_id"] for r in rows} & overlapping
    assert all("style" in r for r in rows)
