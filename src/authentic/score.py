"""Score text files from the command line: load the model once, then score every file named.

    uv run authentic-score FILE [FILE ...]           # one tab-separated line per file
    uv run authentic-score --jsonl FILE [FILE ...]   # the full /score result per file, spans included
    cat post.txt | uv run authentic-score -          # "-" reads standard input

The verdicts are the server's and the extension's (`authentic.server.backends.Scorer`, with the run's calibrated
bands), so a file gets the same label here as the same text in the browser. Files are read as UTF-8 text; a file
that can't be read is reported on stderr and skipped, and the exit status is then 1. Unlike the server, there is
no size limit per file: the model reads long text in 512-token windows.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

from authentic.server.schema import ScoreItem, ScoreResult

STDIN = "-"
COLUMNS = ("file", "verdict", "p_ai", "involvement", "words")


def read_text(name: str) -> str:
    """The file's text (UTF-8, a byte-order mark dropped), or standard input's for "-"."""
    if name == STDIN:
        return sys.stdin.read()
    return Path(name).read_text(encoding="utf-8-sig")


def items(names: Sequence[str], errors: list[str]) -> Iterator[ScoreItem]:
    """One item per readable file, its name as the id; the rest go to `errors` and stderr."""
    for name in names:
        try:
            text = read_text(name)
        except UnicodeDecodeError:
            why = "not UTF-8 text"
        except OSError as e:
            why = e.strerror or type(e).__name__
        else:
            # model_construct skips the server's per-request size limit (MAX_CHARS), which guards the server, not
            # the model.
            yield ScoreItem.model_construct(id=name, text=text)
            continue
        errors.append(name)
        print(f"authentic-score: skipped {name}: {why}", file=sys.stderr)


def chunks(it: Iterator[ScoreItem], size: int) -> Iterator[list[ScoreItem]]:
    batch: list[ScoreItem] = []
    for x in it:
        batch.append(x)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def tsv_row(r: ScoreResult) -> str:
    """file, verdict, P(AI) and involvement (empty when there is no verdict), and the word count."""

    def num(x: float | None) -> str:
        return "" if x is None else f"{x:.4f}"

    return "\t".join((r.id, r.verdict, num(r.p_ai), num(r.involvement), str(r.n_words)))


def load_backend(args: argparse.Namespace):
    from authentic.server.backends import GPUBusy, StubBackend, V1Backend
    from authentic.server.calibration import CalibrationMismatch
    from authentic.server.thresholds import ThresholdMismatch

    if args.backend == "stub":
        return StubBackend(latency_ms=0)
    try:
        return V1Backend(args.run, root=args.root)
    except (GPUBusy, FileNotFoundError, ThresholdMismatch, CalibrationMismatch) as e:
        sys.exit(f"authentic-score: can't load the model: {e}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="authentic-score",
        description=__doc__.splitlines()[0],
        epilog=(
            "Output columns: file, verdict (ai, mixed, unsure, human, or not_enough_signal under 75 words), "
            "P(AI), involvement (the estimated share written by AI), and word count. A verdict is a signal to "
            "read more closely, not proof of how a text was written."
        ),
    )
    ap.add_argument(
        "files", nargs="+", metavar="FILE", help='text files; "-" reads standard input'
    )
    ap.add_argument(
        "--jsonl",
        action="store_true",
        help="one JSON result per line (the /score format), with spans",
    )
    ap.add_argument(
        "--no-spans",
        action="store_true",
        help="with --jsonl: skip the passages, which take a second pass",
    )
    ap.add_argument(
        "--no-header",
        action="store_true",
        help="tab-separated output without the header line",
    )
    ap.add_argument(
        "--batch", type=int, default=8, help="texts per call to the model (default 8)"
    )
    ap.add_argument(
        "--run", default="v1-j", help="run under runs/models (default v1-j)"
    )
    ap.add_argument(
        "--root", type=Path, help="checkout holding runs/ (default: this one)"
    )
    ap.add_argument(
        "--backend",
        choices=["v1", "stub"],
        default="v1",
        help="stub: fake scores with no model, for trying the command out",
    )
    args = ap.parse_args(argv)
    if args.files.count(STDIN) > 1:
        ap.error('"-" (standard input) can be given once')
    if args.batch < 1:
        ap.error("--batch must be at least 1")

    from authentic.server.backends import Scorer

    backend = load_backend(args)
    scorer = Scorer(backend)
    print(f"authentic-score: {backend.model} ({backend.version})", file=sys.stderr)

    spans = args.jsonl and not args.no_spans
    out = sys.stdout
    if not args.jsonl and not args.no_header:
        print("\t".join(COLUMNS), file=out)
    errors: list[str] = []
    for batch in chunks(items(args.files, errors), args.batch):
        for r in scorer.score(batch, spans=spans):
            print(r.model_dump_json() if args.jsonl else tsv_row(r), file=out)
        out.flush()  # results appear as each batch finishes
    return 1 if errors else 0


def cli() -> None:
    sys.exit(main())


if __name__ == "__main__":
    cli()
