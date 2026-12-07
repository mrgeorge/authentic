"""The viewer's HTTP API and page. Served on 127.0.0.1 only (`authentic.viewer.__main__`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel

from authentic.viewer import notes, runs, scoring, sets

STATIC = Path(__file__).parent / "static"
FACETS = ("label", "workflow", "kind", "generator", "length", "slice")


class Filters(BaseModel):
    label: str | None = None
    workflow: str | None = None
    kind: str | None = None
    generator: str | None = None
    length: str | None = None
    slice: str | None = None
    outcome: str | None = None  # fp, fn, error, unsure, short, unscored, ok
    outcome_run: str | None = None  # a run, "any" or "all" (of the chosen runs)
    disagree: bool = False
    spans: str | None = None  # a run: only examples with its token spans
    tag: str | None = None  # a tag, or "*" for any note
    q: str | None = None  # text or id contains
    sort: str = "order"  # order, p_desc, p_asc, gap, shuffle
    sort_run: str | None = None


class QueryIn(BaseModel):
    set: str
    runs: list[str] = []
    filters: Filters = Filters()


class NoteIn(BaseModel):
    set: str
    id: str
    note: str = ""
    tags: list[str] = []


class ScoreIn(BaseModel):
    set: str
    runs: list[str]
    ids: list[str]


def create_app(default_runs: list[str]) -> FastAPI:
    app = FastAPI(title="authentic viewer", docs_url=None, redoc_url=None)
    inline = scoring.Queue()

    def check_set(name: str) -> None:
        if name not in sets.available():
            raise HTTPException(404, f"no set {name!r}")

    def check_runs(names: list[str]) -> list[str]:
        have = set(runs.available_runs())
        bad = [r for r in names if r not in have]
        if bad:
            raise HTTPException(404, f"no runs {bad}")
        return names

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(
            STATIC / "index.html", headers={"Cache-Control": "no-store"}
        )

    @app.get("/static/{name}")
    def static(name: str) -> FileResponse:
        p = (STATIC / name).resolve()
        if p.parent != STATIC.resolve() or not p.exists():
            raise HTTPException(404)
        return FileResponse(p, headers={"Cache-Control": "no-store"})

    @app.get("/api/meta")
    def meta() -> dict:
        return {
            "sets": [
                {"name": s.name, "family": s.family, "description": s.description}
                for s in sets.available().values()
            ],
            "runs": runs.available_runs(),
            "default_runs": default_runs,
            "tags": notes.all_tags(),
        }

    @app.get("/api/set")
    def set_info(set: str, runs_: str = Query("", alias="runs")) -> dict:
        check_set(set)
        df = sets.load(set)
        chosen = check_runs([r for r in runs_.split(",") if r])
        facets = {}
        for c in FACETS:
            vc = df[c].astype(str).where(df[c].notna(), None).value_counts()
            if len(vc) and not (len(vc) == 1 and vc.index[0] in (None, "None")):
                facets[c] = {str(k): int(v) for k, v in vc.items()}
        return {
            "n": len(df),
            "facets": facets,
            "coverage": {r: runs.coverage(set, r) for r in chosen},
            "notes": len(notes.for_set(set)),
        }

    @app.post("/api/query")
    def query(qy: QueryIn) -> dict:
        check_set(qy.set)
        chosen = check_runs(qy.runs)
        f = qy.filters
        df = sets.load(qy.set)
        keep = np.ones(len(df), dtype=bool)
        for c in FACETS:
            v = getattr(f, c)
            if v not in (None, ""):
                keep &= (df[c].astype(str) == v).to_numpy()
        if f.q:
            q = f.q.lower()
            keep &= (
                df.id.str.lower().str.contains(q, regex=False)
                | df.text.str.lower().str.contains(q, regex=False)
            ).to_numpy()
        if f.tag:
            mine = notes.for_set(qy.set)
            ok = {
                k for k, v in mine.items() if f.tag == "*" or f.tag in v.get("tags", [])
            }
            keep &= df.id.isin(ok).to_numpy()
        vs = {r: runs.verdicts(qy.set, r) for r in chosen}
        if f.outcome:
            want = {"error": {"fp", "fn"}}.get(f.outcome, {f.outcome})
            which = (
                chosen if f.outcome_run in (None, "", "any", "all") else [f.outcome_run]
            )
            hits = [
                vs[r].outcome.reindex(df.id).isin(want).to_numpy()
                for r in which
                if r in vs
            ]
            if hits:
                keep &= (
                    np.all(hits, axis=0)
                    if f.outcome_run == "all"
                    else np.any(hits, axis=0)
                )
        if f.disagree and len(chosen) >= 2:
            tones = np.stack([vs[r].tone.reindex(df.id).to_numpy() for r in chosen])
            scored = np.isin(tones, ["ai", "human", "unsure"]).all(axis=0)
            keep &= scored & (tones != tones[0]).any(axis=0)
        if f.spans:
            have = runs.span_ids(qy.set, f.spans)
            keep &= df.id.isin(have).to_numpy()
        ids = df.id[keep]
        if f.sort == "shuffle":
            ids = ids.sample(frac=1, random_state=0)
        elif f.sort in ("p_desc", "p_asc", "gap") and chosen:
            r = f.sort_run if f.sort_run in chosen else chosen[0]
            p = runs.doc_scores(qy.set, r).p_ai.reindex(ids)
            if f.sort == "gap" and len(chosen) >= 2:
                other = next(x for x in chosen if x != r)
                p = (p - runs.doc_scores(qy.set, other).p_ai.reindex(ids)).abs()
            key = p.to_numpy()
            order = np.argsort(
                np.where(np.isnan(key), -np.inf if f.sort != "p_asc" else np.inf, key),
                kind="stable",
            )
            if f.sort != "p_asc":
                order = order[::-1]
            ids = ids.iloc[order]
        out = ids.tolist()
        counts = {}
        for r in chosen:
            counts[r] = {
                str(k): int(v)
                for k, v in vs[r].outcome.reindex(out).value_counts().items()
            }
        return {"ids": out, "n": len(out), "outcomes": counts}

    @app.get("/api/example")
    def example(set: str, id: str, runs_: str = Query("", alias="runs")) -> dict:
        check_set(set)
        chosen = check_runs([r for r in runs_.split(",") if r])
        if id not in sets.index(set):
            raise HTTPException(404, f"no example {id!r} in {set}")
        r = sets.row(set, id)
        meta = {k: _plain(v) for k, v in r.items() if k not in ("text",)}
        out = {
            "id": id,
            "set": set,
            "text": r.text,
            "n_words": int(r.n_words),
            "meta": meta,
            "truth": sets.truth(set, r),
            "runs": {},
            "note": notes.get(set, id),
        }
        if r.get("source_id"):
            out["source_text"] = sets.row(set, r.source_id).text
        for run in chosen:
            s = runs.doc_scores(set, run)
            if id in s.index:
                row = s.loc[id]
                p = float(row.p_ai)
                inv = None if pd.isna(row.involvement) else float(row.involvement)
                b = runs.badge(run, p, inv, int(r.n_words))
                b.update(agg=row["agg"], score_source=row.source)
            else:
                b = runs.badge(run, None, None, int(r.n_words))
            view, src = runs.token_view(set, run, r)
            b.update(
                spans=view["spans"] if view else None,
                words=view["words"] if view else None,
                spans_from=src,
                outcome=runs.outcome(int(r.label), b["verdict"]),
                operating_point=runs.operating_point(run).description,
            )
            out["runs"][run] = b
        return out

    @app.post("/api/notes")
    def save_note(n: NoteIn) -> dict:
        check_set(n.set)
        return notes.put(n.set, n.id, n.note, n.tags)

    @app.post("/api/score")
    def score(s: ScoreIn) -> dict:
        """A few examples go to the viewer's own queue; more start a bulk job in its own process."""
        check_set(s.set)
        check_runs(s.runs)
        if len(s.ids) > 20_000:
            raise HTTPException(400, "at most 20,000 examples per request")
        known = sets.index(s.set)
        ids = [i for i in s.ids if i in known]
        if len(ids) <= scoring.INLINE_MAX:
            return {"jobs": [inline.submit(s.set, r, ids).public() for r in s.runs]}
        return {"jobs": [scoring.spawn(s.set, s.runs, ids)]}

    @app.get("/api/jobs")
    def jobs() -> dict:
        return {"jobs": inline.status() + scoring.file_jobs()}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: str) -> dict:
        inline.cancel(job_id)
        return {"ok": True}

    return app


def _plain(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_plain(x) for x in v]
    return v
