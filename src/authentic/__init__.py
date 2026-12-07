"""authentic: local-first detection of AI-generated and AI-assisted text."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
EVAL_DIR = DATA_DIR / "eval"
RUNS_DIR = PROJECT_ROOT / "runs"

# The line under the title of every document this project writes, generated ones included: readers should know
# before they start that a text was written with an AI tool.
DOC_DISCLOSURE = "> Written with Claude Code."
