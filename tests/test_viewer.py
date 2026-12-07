"""The example viewer: sets and truth spans, badges from bands or a threshold, notes, and the API, on a tiny
synthetic checkout (no real data, no model)."""

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import authentic
from authentic import viewer

# Synthetic texts written for these tests.
HUMAN = (
    "Our team spent the spring rebuilding the scheduling tool that field crews use every morning. "
    "The old version made people tap through four screens to log a single visit, so most of them gave up. "
    "We sat with six crews for a week and wrote down every place they hesitated. "
    "The new flow fits on one screen, and logging a visit now takes about ten seconds. "
    "Crews in the northern region tried it first and sent back a long list of small fixes."
)
INSERT = "Every one of these changes came straight from what the crews told us during those visits."
SPLICE = HUMAN.replace("We sat with", INSERT + " We sat with")
POLISH = HUMAN.replace(
    "made people tap through four screens",
    "forced staff to navigate four separate screens",
)
BRIEF = " ".join(
    ["This generated update describes a brand new scheduling workflow for crews."] * 9
)
LONG_HUMAN = " ".join([HUMAN] * 2)


@pytest.fixture
def root(tmp_path, monkeypatch):
    for name in ("DATA_DIR", "RAW_DIR", "EVAL_DIR", "RUNS_DIR"):
        monkeypatch.setattr(authentic, name, getattr(authentic, name))
    d = tmp_path / "data" / "train"
    d.mkdir(parents=True)
    rows = [
        ("human:a", HUMAN, 0, "human", "a", "human"),
        ("human:b", LONG_HUMAN, 0, "human", "b", "human"),
        ("gen:splice:a", SPLICE, 1, "splice", "a", "gen"),
        ("gen:a", POLISH, 1, "polish", "a", "gen"),
        ("gen:brief:c", BRIEF, 1, "brief", "c", "gen"),
    ]
    df = pd.DataFrame(
        rows, columns=["id", "text", "label", "workflow", "human_doc_id", "generator"]
    )
    df["kind"] = "work email"
    df["n_words"] = df.text.str.split().str.len()
    df.to_parquet(d / "val.parquet")
    df.to_parquet(d / "train.parquet")

    runs = tmp_path / "runs"
    for run in ("v1-x", "v1-y"):
        m = runs / "models" / run
        m.mkdir(parents=True)
        (m / "config.json").write_text(json.dumps({"normalize": "none"}))
        (m / "weights.safetensors").write_bytes(b"")
    (runs / "models" / "v1-x" / "calibration.json").write_text(
        json.dumps(
            {
                "alpha_human": 0.01,
                "alpha_ai": 0.05,
                "aggregation": {"250": "max over 512-token windows, stride 384"},
                "buckets": [
                    {
                        "min_words": 75,
                        "temperature": 1.0,
                        "ai_above": 0.9,
                        "human_below": 0.2,
                    },
                    {
                        "min_words": 100,
                        "temperature": 1.0,
                        "ai_above": 0.8,
                        "human_below": 0.3,
                    },
                ],
            }
        )
    )
    s = runs / "scores" / "trainset"
    s.mkdir(parents=True)
    pd.DataFrame(
        {
            "id": df.id,
            "p_ai": [0.95, 0.10, 0.95, 0.99, 0.999],
            "involvement": [0.9, 0.0, 0.3, 0.8, 1.0],
        }
    ).to_parquet(s / "authentic-v1-x-win.parquet")
    pd.DataFrame(
        {"id": df.id[:4], "p_ai": [0.05, 0.10, 0.97, 0.99], "involvement": 0.5}
    ).to_parquet(s / "authentic-v1-y.parquet")
    viewer.configure(tmp_path)
    from authentic.viewer import runs as R
    from authentic.viewer import sets as S

    S.load.cache_clear()
    S.index.cache_clear()
    R.config.cache_clear()
    R.normalizers.cache_clear()
    R._scores.clear()
    R._ops.clear()
    R._verdicts.clear()
    R._pickles.clear()
    return tmp_path


def test_find_root_prefers_a_checkout_with_data(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "runs").mkdir()
    assert viewer.find_root(tmp_path) == tmp_path


def test_truth_spans(root):
    from authentic.viewer import sets

    v = sets.load("val")
    assert dict(zip(v.id, v.source_id))["gen:splice:a"] == "human:a"
    sp = sets.truth("val", sets.row("val", "gen:splice:a"))
    assert [SPLICE[s["start"] : s["end"]] for s in sp["spans"]] == [INSERT]
    assert sp["spans"][0]["cls"] == "ai_generated"

    po = sets.truth("val", sets.row("val", "gen:a"))
    marked = " ".join(POLISH[s["start"] : s["end"]] for s in po["spans"])
    # "screens" opens a kept 3-word run ("screens to log"), so it counts as the person's
    assert marked == "forced staff to navigate four separate"
    assert all(s["cls"] == "ai_assisted" for s in po["spans"])
    assert 0 < po["ai_share"] < 0.5

    br = sets.truth("val", sets.row("val", "gen:brief:c"))
    assert (
        br["spans"] == [{"start": 0, "end": len(BRIEF), "cls": "ai_generated"}]
        and br["ai_share"] == 1.0
    )
    assert sets.truth("val", sets.row("val", "human:a"))["spans"] == []


def test_badges_from_bands_and_threshold(root):
    from authentic.viewer import runs

    assert runs.available_runs() == ["v1-x", "v1-y"]
    assert runs.operating_point("v1-x").kind == "bands"
    b = runs.badge("v1-x", 0.95, 0.9, 80)
    assert (b["verdict"], b["bucket"]) == ("ai", [75, 99])
    assert runs.badge("v1-x", 0.85, 0.9, 80)["verdict"] == "unsure"
    assert (
        runs.badge("v1-x", 0.85, 0.9, 120)["verdict"] == "ai"
    )  # the 100+ bucket's edge is lower
    assert runs.badge("v1-x", 0.95, 0.2, 80)["verdict"] == "mixed"
    assert runs.badge("v1-x", 0.1, 0.0, 80)["verdict"] == "human"
    assert runs.badge("v1-x", 0.99, 1.0, 40)["verdict"] == "not_enough_signal"
    assert runs.badge("v1-x", None, None, 80)["verdict"] == "unscored"
    # v1-y: no bands, no stored threshold, too few val humans to set one
    assert runs.operating_point("v1-y").kind == "none"
    assert runs.outcome(0, "ai") == "fp" and runs.outcome(1, "human") == "fn"
    assert runs.outcome(1, "mixed") == "ok" and runs.outcome(0, "unsure") == "unsure"


def test_scores_reload_when_a_file_changes(root):
    import os

    from authentic.viewer import runs

    assert runs.doc_scores("val", "v1-x").loc["human:a", "agg"] == "max"
    p = runs.viewer_scores_path("val", "v1-x")
    p.parent.mkdir(parents=True)
    pd.DataFrame({"id": ["human:a"], "p_ai": [0.01], "involvement": [0.0]}).to_parquet(
        p
    )
    os.utime(p, (1e9, 2e9))
    s = runs.doc_scores("val", "v1-x")
    assert s.loc["human:a", "source"] == "viewer" and s.loc[
        "human:a", "p_ai"
    ] == pytest.approx(0.01)
    assert s.loc["human:a", "involvement"] == pytest.approx(0.0)


def test_word_view_maps_token_probs_to_words(root):
    from authentic.viewer import runs

    text = "alpha beta gamma delta"
    offsets = np.array([[0, 5], [5, 10], [10, 16], [16, 22]])
    probs = np.array(
        [[0.9, 0.05, 0.05], [0.9, 0.05, 0.05], [0.1, 0.1, 0.8], [0.1, 0.1, 0.8]],
        dtype=np.float32,
    )
    v = runs.word_view(text, lambda t: t, probs, offsets)
    assert [w[:2] for w in v["words"]] == [[0, 5], [6, 10], [11, 16], [17, 22]]
    assert v["words"][2][3] == pytest.approx(0.8)
    assert {s["cls"] for s in v["spans"]} <= {"human", "ai_generated", "ai_assisted"}


def test_notes_round_trip(root):
    from authentic.viewer import notes

    assert notes.get("val", "human:a") == {"note": "", "tags": []}
    e = notes.put(
        "val", "human:a", "reads like boilerplate", ["fp", " boilerplate ", ""]
    )
    assert e["tags"] == ["boilerplate", "fp"] and "updated" in e
    assert notes.for_set("val")["human:a"]["note"] == "reads like boilerplate"
    assert notes.all_tags() == ["boilerplate", "fp"]
    notes.put("val", "human:a", "", [])
    assert notes.for_set("val") == {}
    assert (root / "runs" / "viewer" / "notes.json").exists()


def test_api(root):
    from authentic.viewer.app import create_app

    c = TestClient(create_app(["v1-x", "v1-y"]))
    meta = c.get("/api/meta").json()
    assert [s["name"] for s in meta["sets"]] == ["val", "train"]
    info = c.get("/api/set", params={"set": "val", "runs": "v1-x,v1-y"}).json()
    assert (
        info["facets"]["workflow"]["human"] == 2
        and info["coverage"]["v1-x"]["docs"] == 5
    )

    q = lambda **f: c.post(
        "/api/query", json={"set": "val", "runs": ["v1-x", "v1-y"], "filters": f}
    ).json()
    assert q()["n"] == 5
    assert q(workflow="polish")["ids"] == ["gen:a"]
    assert q(outcome="fp", outcome_run="v1-x")["ids"] == [
        "human:a"
    ]  # P(AI) 0.95 > 0.9 at 75 words
    assert q(outcome="unscored", outcome_run="v1-y")["n"] == 5
    assert q(sort="p_asc", sort_run="v1-x")["ids"][0] == "human:b"

    ex = c.get(
        "/api/example", params={"set": "val", "id": "gen:splice:a", "runs": "v1-x"}
    ).json()
    assert ex["truth"]["workflow"] == "splice" and ex["source_text"] == HUMAN
    r = ex["runs"]["v1-x"]
    assert r["verdict"] == "mixed" and r["outcome"] == "ok" and r["spans"] is None
    assert c.get("/api/example", params={"set": "val", "id": "nope"}).status_code == 404
    assert (
        c.get(
            "/api/example", params={"set": "val", "id": "human:a", "runs": "v9"}
        ).status_code
        == 404
    )

    c.post(
        "/api/notes", json={"set": "val", "id": "gen:a", "note": "check", "tags": ["x"]}
    )
    assert q(tag="x")["ids"] == ["gen:a"] and q(tag="*")["ids"] == ["gen:a"]
    assert (
        c.get("/").status_code == 200 and c.get("/static/viewer.js").status_code == 200
    )
    assert c.get("/static/..%2F__init__.py").status_code == 404
