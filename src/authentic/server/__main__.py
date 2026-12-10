"""Run the `/score` server on 127.0.0.1 (never any other interface).

    uv run python -m authentic.server [--port 8787] [--latency-ms 150]
    uv run python -m authentic.server --backend v1 [--run v1-j] [--root /path/to/main/checkout]

The v1 backend uses the run's calibrated bands (runs/models/<run>/calibration.json) when it has them; --threshold
or --no-calibration falls back to one threshold and no "unsure" band.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HOST = "127.0.0.1"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="python -m authentic.server", description=__doc__.splitlines()[0]
    )
    ap.add_argument("--backend", choices=["stub", "v1"], default="stub")
    ap.add_argument(
        "--run", default="v1-j", help="v1 run under runs/models (real backend)"
    )
    ap.add_argument(
        "--root",
        type=Path,
        help="checkout holding runs/ and data/ (real backend; default: this one)",
    )
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument(
        "--latency-ms", type=float, default=150.0, help="stub: added latency per batch"
    )
    ap.add_argument(
        "--threshold",
        type=float,
        help="override the bands with one 1%%-FPR threshold (v1: needs --threshold-aggregation)",
    )
    ap.add_argument(
        "--no-calibration",
        action="store_true",
        help="v1: ignore the run's bands, use its stored threshold",
    )
    ap.add_argument(
        "--threshold-aggregation",
        choices=["max", "first512"],
        help="how the overriding threshold's scores were aggregated over windows; v1 refuses anything but max",
    )
    ap.add_argument(
        "--threshold-stride",
        type=int,
        default=384,
        help="window stride the overriding threshold used",
    )
    ap.add_argument(
        "--mixed-involvement",
        type=float,
        default=None,
        help="flagged texts below this involvement read as mixed",
    )
    ap.add_argument(
        "--extension-id",
        help="accept only this extension's origin: a Chrome extension id, or the Firefox add-on's "
        "internal UUID from about:debugging (default: any chrome-extension:// or moz-extension://)",
    )
    args = ap.parse_args(argv)

    import uvicorn

    from authentic.server.app import create_app
    from authentic.server.backends import GPUBusy, Scorer, StubBackend, V1Backend
    from authentic.server.calibration import CalibrationMismatch
    from authentic.server.thresholds import StoredThreshold, ThresholdMismatch
    from authentic.server.verdict import MIXED_INVOLVEMENT

    if args.backend == "stub":
        backend = StubBackend(
            latency_ms=args.latency_ms,
            **({"threshold": args.threshold} if args.threshold else {}),
        )
    else:
        override = None
        if args.threshold is not None:
            if args.threshold_aggregation is None:
                sys.exit("--threshold needs --threshold-aggregation for the v1 backend")
            override = StoredThreshold(
                threshold=args.threshold,
                fpr=0.01,
                aggregation=args.threshold_aggregation,
                window=512,
                stride=args.threshold_stride,
                n_val=0,
                source="--threshold on the command line",
            )
        try:
            backend = V1Backend(
                args.run,
                threshold=override,
                root=args.root,
                calibrate=not args.no_calibration,
            )
        except (
            GPUBusy,
            FileNotFoundError,
            ThresholdMismatch,
            CalibrationMismatch,
        ) as e:
            sys.exit(f"refusing to start the v1 backend: {e}")
    mixed = (
        MIXED_INVOLVEMENT if args.mixed_involvement is None else args.mixed_involvement
    )
    app = create_app(
        Scorer(backend, mixed_involvement=mixed), extension_id=args.extension_id
    )
    print(
        f"authentic /score: {backend.name} backend ({backend.model} {backend.version}) on http://{HOST}:{args.port}"
    )
    if isinstance(backend, V1Backend) and backend.calibration:
        c = backend.calibration
        for k in c.buckets:
            words = f"{k.min_words}-{k.max_words}" if k.max_words else f"{k.min_words}+"
            print(
                f"  {words:>8} words: T {k.temperature:.3f}, likely AI above {k.ai_above:.4f}, likely human below {k.human_below:.4f}"
            )
        print(
            f"bands ({c.alpha_human:.0%} of humans in likely AI, {c.alpha_ai:.0%} of AI in likely human): {c.source}"
        )
    elif isinstance(backend, V1Backend):
        op = backend.operating_point
        print(
            f"threshold {op.threshold} ({op.aggregation} over {op.window}-token windows, stride {op.stride}): {op.source}"
        )
    # access_log off: paths are harmless, but nothing about requests needs to be kept
    uvicorn.run(app, host=HOST, port=args.port, access_log=False, log_level="warning")


if __name__ == "__main__":
    main()
