"""Validation scored on its first N words (100 by default), for a finished run: runs/reports/post/valN-<run>.parquet.

    uv run python -m authentic.eval.val100 v1-j          # first 100 words
    uv run python -m authentic.eval.val100 v1-j 75       # first 75 (calibration's shorter views)

Each text gets the run's inference normalization, then is cut to its first N words (one window), and scored
with `predict_heads`. Columns: id, p_ai, involvement.
"""

from __future__ import annotations

import sys

import pandas as pd

from authentic import DATA_DIR, RUNS_DIR


def main() -> None:
    from authentic.model import train as T

    run = sys.argv[1]
    words = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    val = pd.read_parquet(DATA_DIR / "train" / "val.parquet", columns=["id", "text"])
    model, tok, norm = T.load_run(run)
    h = T.predict_heads(model, tok, [T.first_words(norm(t), words) for t in val.text])
    out = RUNS_DIR / "reports" / "post"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"id": val.id.to_numpy(), "p_ai": h["p_ai"], "involvement": h["involvement"]}
    ).to_parquet(out / f"val{words}-{run}.parquet")
    print(f"val{words}", run, len(val))


if __name__ == "__main__":
    main()
