"""Hard-negative mining: human texts a detector scores as AI-like, for the next run to train on.

    uv run python -m authentic.data.hardneg mine --run v1-g      # pool, held-out humans, scores, hard negatives
    uv run python -m authentic.data.hardneg measure v1-g v1-h    # held-out human flag rates per run

- **The pool** is human text that `run` never trained on:
  - *fresh* documents: eligible pre-ChatGPT documents from the training sources that the build left out. These
    are what the per-kind caps dropped (product pages, email) and LinkedIn posts past the per-author cap. Test
    authors and documents are excluded, and so is anything already in training, validation or a test set, or
    sharing a passage with a test human;
  - *undrawn* training humans, ours and external, that `run`'s sampler never reached up to its selected step
    (replayed exactly).
- **Held out:** fresh documents in the validation split are never mined. They're the human set the next run is
  measured on (`measure`), since neither run trains or selects on them.
- **Scores** are the run's P(AI) at inference, on the first 512 tokens and on the first 100 words.
- **Hard negatives** are pool texts above the run's 5%-FPR threshold on validation humans, in either view.
- Texts get the training build's normalization (`trainset._normalize`) and rows its columns, so the training
  loop takes them like any human row (`--hard-negatives`).

Everything is written to data/train/hardneg/ (local; data/ is never committed).
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from authentic import DATA_DIR, RUNS_DIR
from authentic.data import workdocs

OUT = DATA_DIR / "train" / "hardneg"
MINE_FPR = 0.05
FLAG_FPR = 0.01
MIN_WORDS = 50


def _used_ids() -> set[str]:
    """Every document id in training, validation or a test set."""
    used: set[str] = set()
    for f in ("train", "val"):
        d = pd.read_parquet(
            DATA_DIR / "train" / f"{f}.parquet", columns=["human_doc_id"]
        )
        used |= set(d.human_doc_id.dropna())
    for f in (DATA_DIR / "eval").glob("*.parquet"):
        cols = pd.read_parquet(f).columns
        d = pd.read_parquet(f, columns=[c for c in ("doc_id", "id") if c in cols])
        for c in d.columns:
            used |= set(d[c].astype(str))
    return used


def _human_rows(docs: pd.DataFrame) -> pd.DataFrame:
    """Pool documents as training rows, as `trainset.build` makes them."""
    from authentic.data.trainset import COLUMNS, _normalize
    from authentic.eval.testsets import n_words

    rows = docs.assign(
        id="human:" + docs.doc_id,
        label=0,
        generator="human",
        family="human",
        workflow="human",
        style=None,
        edit_type=None,
        change=np.nan,
        human_doc_id=docs.doc_id,
        round=0,
    )
    rows = _normalize(rows.reset_index(drop=True))
    rows["n_words"] = rows.text.map(n_words)
    return rows[rows.n_words >= MIN_WORDS][COLUMNS].reset_index(drop=True)


def fresh() -> pd.DataFrame:
    """Fresh documents (train and validation splits), as training rows."""
    from authentic.data.splits import OVERLAP_MIN, test_overlap

    docs = workdocs.select_train(caps={})
    li = workdocs.linkedin_posts()
    li = li[li.split != "test"]
    li_rows = workdocs._linkedin_rows(li).assign(
        group="linkedin-author:" + li.name.map(workdocs._author_hash).str[:12].values,
        split=li.split.values,
    )
    docs = pd.concat([docs, li_rows], ignore_index=True)
    docs = docs[~docs.doc_id.isin(_used_ids())]
    docs = docs[test_overlap(docs.text) < OVERLAP_MIN]
    return _human_rows(docs)


def drawn(run: str) -> dict[str, int]:
    """Draws per training row (ours and external) up to `run`'s selected checkpoint, by replaying its sampler."""
    from authentic.data.canonical import NORMALIZERS, VERSION_2, training_view
    from authentic.model import train as T

    cfg = json.loads((T.RUNS / run / "config.json").read_text())
    step = json.loads((T.RUNS / run / "best.json").read_text())["step"]
    if cfg.get("hard_negatives"):
        raise NotImplementedError(
            "replaying a run trained with hard negatives isn't supported yet"
        )
    ours = pd.read_parquet(DATA_DIR / "train" / "train.parquet")
    norm = NORMALIZERS[cfg["normalize"]]
    view = training_view if cfg["normalize"] == VERSION_2 else (lambda t: t)
    texts = ours.text.map(view).map(norm).tolist()
    frames, ext = [ours], None
    if cfg.get("external"):
        ext = pd.read_parquet(DATA_DIR / "external" / "train.parquet")
        frames.append(ext)
        texts += ext.text.map(norm).tolist()
    sampler = T.make_sampler(cfg, ours, ext)
    rng = np.random.default_rng(cfg["seed"])
    hits = np.zeros(len(texts), int)
    for _ in range(step):
        for i in sampler.draw(rng, cfg["batch"]):
            hits[i] += 1
            T.crop(texts[i], rng, jitter=cfg["jitter"])  # crops use the same generator
    return dict(zip(pd.concat(frames).id, hits))


def undrawn(run: str) -> pd.DataFrame:
    """Training humans, ours and external, that `run` never drew."""
    hits = drawn(run)
    frames = [pd.read_parquet(DATA_DIR / "train" / "train.parquet")]
    frames.append(
        pd.read_parquet(DATA_DIR / "external" / "train.parquet").assign(round=0)
    )
    rows = pd.concat(frames, ignore_index=True)
    return rows[(rows.label == 0) & (rows.id.map(hits) == 0)].reset_index(drop=True)


def score(run: str, rows: pd.DataFrame) -> pd.DataFrame:
    """`run`'s P(AI) per row, on the first 512 tokens and the first 100 words."""
    from authentic.model import train as T

    model, tok, norm = T.load_run(run)
    texts = rows.text.map(norm).tolist()
    full = T.predict_heads(model, tok, texts)["p_ai"]
    short = T.predict_heads(model, tok, [T.first_words(t, 100) for t in texts])["p_ai"]
    return pd.DataFrame({"id": rows.id.to_numpy(), "p_full": full, "p_100": short})


def val_thresholds(run: str, fpr: float) -> dict[str, float]:
    """`run`'s thresholds that flag `fpr` of validation humans, per view (scored here, so it's self-contained)."""
    from authentic.eval.metrics import threshold_at_fpr

    val = pd.read_parquet(DATA_DIR / "train" / "val.parquet")
    humans = val[val.label == 0]
    cache = OUT / f"val-humans-{run}.parquet"
    s = pd.read_parquet(cache) if cache.exists() else score(run, humans)
    s.to_parquet(cache)
    return {
        v: float(threshold_at_fpr(s[f"p_{v}"].to_numpy(), fpr)) for v in ("full", "100")
    }


def mine(run: str) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    f = fresh()
    pool = pd.concat([f[f.split == "train"], undrawn(run)], ignore_index=True)
    pool = pool.drop_duplicates("id").reset_index(drop=True)
    heldout = f[f.split == "val"].reset_index(drop=True)
    pool.to_parquet(OUT / "pool.parquet")
    heldout.to_parquet(OUT / "heldout.parquet")
    s = score(run, pool)
    s.to_parquet(OUT / f"scores-{run}.parquet")
    t = val_thresholds(run, MINE_FPR)
    hard = (s.p_full > t["full"]).to_numpy() | (s.p_100 > t["100"]).to_numpy()
    out = pool[hard].reset_index(drop=True)
    out.to_parquet(OUT / f"hard-{run}.parquet")
    stats = {
        "run": run,
        "thresholds_5pct_fpr": t,
        "pool": len(pool),
        "heldout": len(heldout),
        "hard": len(out),
        "hard_by_kind": out.kind.value_counts().to_dict(),
        "pool_by_kind": pool.kind.value_counts().to_dict(),
    }
    (OUT / f"hard-{run}.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def measure(*runs: str) -> pd.DataFrame:
    """Held-out humans per run: scores and whether each is above the run's 1%-FPR validation threshold."""
    heldout = pd.read_parquet(OUT / "heldout.parquet")
    report = RUNS_DIR / "reports" / "post"
    report.mkdir(parents=True, exist_ok=True)
    frames = []
    for run in runs:
        s = score(run, heldout)
        t = val_thresholds(run, FLAG_FPR)
        s = s.assign(
            run=run,
            flag_full=s.p_full > t["full"],
            flag_100=s.p_100 > t["100"],
            group=heldout.group.to_numpy(),
            kind=heldout.kind.to_numpy(),
        )
        s.to_parquet(report / f"heldout-{run}.parquet")
        frames.append(s)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mine")
    m.add_argument("--run", required=True)
    me = sub.add_parser("measure")
    me.add_argument("runs", nargs="+")
    args = ap.parse_args()
    if args.cmd == "mine":
        print(json.dumps(mine(args.run), indent=2))
    else:
        d = measure(*args.runs)
        print(d.groupby("run")[["flag_full", "flag_100"]].mean().mul(100).round(2))


if __name__ == "__main__":
    main()
