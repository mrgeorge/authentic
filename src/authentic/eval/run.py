"""Score test sets with detectors, caching results per (test set, detector).

    uv run python -m authentic.eval.run --detectors zs-qwen35-2b heuristic --testsets raid wild_2026
    uv run python -m authentic.eval.run --detectors zs-qwen35-4b --where "length_bucket == 'full'" --limit 1000

Scores land in runs/scores/<testset>/<detector>.parquet (columns: id + one column per score name).
Already-scored ids are skipped, so runs are resumable and new rows can be added incrementally.
"""

from __future__ import annotations

import argparse
import time

import pandas as pd

from authentic import RUNS_DIR
from authentic.detectors.registry import ALL_DETECTORS, DETECTORS
from authentic.eval import testsets

SCORES_DIR = RUNS_DIR / "scores"
CHUNK = 200


def score_path(testset: str, detector: str):
    return SCORES_DIR / testset / f"{detector}.parquet"


def load_scores(testset: str, detector: str) -> pd.DataFrame | None:
    p = score_path(testset, detector)
    return pd.read_parquet(p) if p.exists() else None


TRAINSET = "trainset"  # data/train/{train,val}.parquet from `make data`: teacher scores and label-noise checks


def _frame(name: str) -> pd.DataFrame:
    if name != TRAINSET:
        return testsets.load(name)
    from authentic.data.trainset import OUT

    return pd.concat(
        [pd.read_parquet(OUT / f"{s}.parquet") for s in ("train", "val")],
        ignore_index=True,
    )


def run(
    detector_name: str,
    testset_names: list[str],
    limit: int | None = None,
    where: str | None = None,
) -> None:
    det = None
    for ts in testset_names:
        df = _frame(ts)
        if where:
            df = df.query(where)
        if limit:
            df = df.sample(min(limit, len(df)), random_state=0)
        done = load_scores(ts, detector_name)
        todo = df if done is None else df[~df["id"].isin(done["id"])]
        if todo.empty:
            print(f"[{detector_name}] {ts}: cached ({len(done)} rows)")
            continue
        if det is None:
            det = ALL_DETECTORS[detector_name]()
        # Random (seeded) order so partial results are an unbiased sample; each chunk is then sorted by
        # length below, which keeps most of the padding efficiency for batched classifiers.
        todo = todo.sample(frac=1.0, random_state=0)
        path = score_path(ts, detector_name)
        path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        for i in range(0, len(todo), CHUNK):
            chunk = todo.iloc[i : i + CHUNK]
            chunk = chunk.iloc[chunk["text"].str.len().argsort()[::-1]]
            scores = pd.DataFrame(det.score(chunk["text"].tolist()))
            scores.insert(0, "id", chunk["id"].values)
            done = (
                scores if done is None else pd.concat([done, scores], ignore_index=True)
            )
            done.to_parquet(path, index=False)
            n = i + len(chunk)
            rate = n / (time.time() - t0)
            print(
                f"[{detector_name}] {ts}: {n}/{len(todo)} ({rate:.1f} texts/s)",
                flush=True,
            )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--detectors", nargs="+", default=list(DETECTORS))
    p.add_argument(
        "--testsets",
        nargs="+",
        default=list(testsets.BUILDERS),
        help=f"test set names, or {TRAINSET!r} for the assembled training set (scores go to runs/scores/{TRAINSET}/)",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="random subset per test set, taken after --where (seeded, so repeat runs pick the same rows)",
    )
    p.add_argument(
        "--where",
        default=None,
        help="pandas query selecting rows to score, e.g. \"length_bucket == 'full' and attack == 'none'\"",
    )
    args = p.parse_args()
    for d in args.detectors:
        run(d, args.testsets, args.limit, args.where)


if __name__ == "__main__":
    main()
