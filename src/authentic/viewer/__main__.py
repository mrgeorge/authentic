"""Start the example viewer on 127.0.0.1 (never any other interface).

uv run python -m authentic.viewer [--runs v1-f v1-j] [--port 8790] [--root /path/to/checkout]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from authentic import viewer

HOST = "127.0.0.1"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="python -m authentic.viewer", description=__doc__.splitlines()[0]
    )
    ap.add_argument(
        "--runs", nargs="+", default=["v1-f", "v1-j"], help="runs shown by default"
    )
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument(
        "--root",
        type=Path,
        help="checkout holding data/ and runs/ (default: found automatically)",
    )
    a = ap.parse_args(argv)

    root = (a.root or viewer.find_root()).resolve()
    viewer.configure(root)  # before anything else imports authentic's path constants

    import uvicorn

    from authentic.viewer.app import create_app

    print(
        f"authentic viewer: data and runs from {root}; notes and on-demand scores in {root / 'runs' / 'viewer'}"
    )
    print(f"open http://{HOST}:{a.port}")
    uvicorn.run(create_app(a.runs), host=HOST, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
