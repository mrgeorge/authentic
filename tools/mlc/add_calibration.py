"""Copy a run's browser bands into its build's authentic-model.json, where the extension reads them.

The bands come from `authentic.model.fit_calibration` on this build's own scores (check_engine.py's raw ones),
as runs/models/<run>/calibration-browser.json. The engine
then gives "likely AI / unsure / likely human" per length bucket, as the server does with calibration.json. The
file's `threshold` stays: builds or engines without bands fall back to it.

  python add_calibration.py <calibration-browser.json> <weights dir>/authentic-model.json   (any Python 3)
"""

import json
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
cal = json.loads(src.read_text())
model = json.loads(dst.read_text())
if cal.get("run") != model.get("run"):
    sys.exit(f"{src} is for run {cal.get('run')!r}, {dst} for {model.get('run')!r}")
if cal.get("scores") != "browser":
    sys.exit(f"{src}: bands fitted on {cal.get('scores')!r} scores; the extension needs the browser build's own")

keep = ("min_words", "temperature", "ai_above", "human_below")
model["calibration"] = {
    "procedure": cal.get("procedure"),
    "alpha_human": cal["alpha_human"],
    "alpha_ai": cal["alpha_ai"],
    "aggregation": cal["aggregation"],
    "buckets": [{k: b[k] for k in keep} for b in cal["buckets"]],
}
dst.write_text(json.dumps(model, indent=1) + "\n")
print(f"{dst}: {len(cal['buckets'])} buckets from {src}")
