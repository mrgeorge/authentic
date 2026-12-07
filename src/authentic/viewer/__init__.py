"""A local example viewer: flip through texts from our datasets and see how each run labels them against the truth.

    uv run python -m authentic.viewer                 # http://127.0.0.1:8790, runs v1-f and v1-j
    uv run python -m authentic.viewer --runs v1-f v1-j v1-k --port 8790

Localhost only. Reads data/ and runs/ (from this checkout, or the main checkout when run from a worktree without
them); writes only under runs/viewer/ (on-demand scores, token spans, notes). See docs/viewer.md.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import authentic


def find_root(start: Path | None = None) -> Path:
    """The checkout that holds data/ and runs/: this one, or the main checkout when this is a git worktree."""
    here = start or authentic.PROJECT_ROOT
    if (here / "data").is_dir() and (here / "runs").is_dir():
        return here
    out = subprocess.run(
        [
            "git",
            "-C",
            str(here),
            "rev-parse",
            "--path-format=absolute",
            "--git-common-dir",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    common = Path(out.stdout.strip()).parent if out.returncode == 0 else here
    return common if (common / "data").is_dir() else here


def configure(root: Path) -> None:
    """Point the package's data and runs paths at `root`. Must run before other authentic modules are imported,
    since they bind these constants at import time."""
    authentic.DATA_DIR = root / "data"
    authentic.RAW_DIR = authentic.DATA_DIR / "raw"
    authentic.EVAL_DIR = authentic.DATA_DIR / "eval"
    authentic.RUNS_DIR = root / "runs"
