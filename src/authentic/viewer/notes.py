"""Notes and tags per example, in `runs/viewer/notes.json` (local-only, never committed).

Keyed by "<set>/<id>": {"note": str, "tags": [str], "updated": ISO time (UTC)}. Written whole on every change, via
a temporary file, so a crash never leaves half a file.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import UTC, datetime
from pathlib import Path

import authentic

_lock = threading.Lock()


def path() -> Path:
    return authentic.RUNS_DIR / "viewer" / "notes.json"


def load() -> dict[str, dict]:
    p = path()
    return json.loads(p.read_text()) if p.exists() else {}


def key(set_name: str, id_: str) -> str:
    return f"{set_name}/{id_}"


def get(set_name: str, id_: str) -> dict:
    return load().get(key(set_name, id_), {"note": "", "tags": []})


def put(set_name: str, id_: str, note: str, tags: list[str]) -> dict:
    tags = sorted({t.strip() for t in tags if t.strip()})
    with _lock:
        data = load()
        k = key(set_name, id_)
        if not note.strip() and not tags:
            data.pop(k, None)
            entry = {"note": "", "tags": []}
        else:
            entry = {
                "note": note,
                "tags": tags,
                "updated": datetime.now(UTC).isoformat(timespec="seconds"),
            }
            data[k] = entry
        p = path()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
        os.replace(tmp, p)
    return entry


def for_set(set_name: str) -> dict[str, dict]:
    prefix = f"{set_name}/"
    return {k[len(prefix) :]: v for k, v in load().items() if k.startswith(prefix)}


def all_tags() -> list[str]:
    return sorted({t for v in load().values() for t in v.get("tags", [])})
