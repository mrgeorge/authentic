"""Scoring examples with MLX for the viewer, cached under `runs/viewer/` (local-only, never committed).

For each text it stores what the server's v1 backend computes:
- doc scores (only where no cached source has them): P(AI) as the max over 512-token windows and involvement as
  their mean (`AuthenticMLX` with windows, i.e. `predict_windowed`), in `runs/viewer/scores/<set>/<run>.parquet`;
- token-head output (`predict_tokens`, mapped onto the text as shown by `runs.word_view`): the server's spans and
  each word's class probabilities, in `runs/viewer/spans/<set>/<run>.pkl`.

Two ways in, both sharing one lock file (`runs/viewer/gpu.lock`), so only one of them scores at a time:
- the page's "Score with" button: a queue on a thread inside the viewer, for a few examples at a time;
- bulk, from a terminal or the page's "Score filtered" button:

      uv run python -m authentic.viewer.scoring --set val --runs v1-f v1-j            # whatever is missing
      uv run python -m authentic.viewer.scoring --set linkedin --runs v1-j --what spans --limit 500

  It waits while a training or scoring job holds the GPU (`authentic.model.train`, `authentic.eval`,
  `post_scores`, `check-engine.mjs`), then re-runs itself as `python -m authentic.eval.viewer_scores`, so that
  other sessions' GPU checks, which look for `authentic.eval`, see it while it scores.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import pickle
import queue
import re
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from authentic import viewer

GPU_JOBS = (
    "authentic.model.train",
    "authentic.eval",
    "post_scores",
    "check-engine.mjs",
)
BATCH = 8
POLL_S = 30
INLINE_MAX = 50  # the viewer's own queue takes at most this many examples per request


def gpu_jobs(allow: tuple[str, ...] = ()) -> list[str]:
    """`pid command` lines of other processes that hold or will hold the GPU, except the kinds in `allow`."""
    pattern = "|".join(re.escape(j) for j in GPU_JOBS if j not in allow)
    out = subprocess.run(
        ["pgrep", "-fl", pattern], capture_output=True, text=True, check=False
    )
    mine = {os.getpid(), os.getppid()}
    lines = []
    for line in out.stdout.splitlines():
        pid = line.strip().partition(" ")[0]
        if pid.isdigit() and int(pid) not in mine:
            lines.append(line.strip()[:160])
    return lines


class GpuLock:
    """An exclusive flock on runs/viewer/gpu.lock, held while scoring; the OS drops it if the process dies."""

    def __init__(self) -> None:
        from authentic.viewer import runs

        self.path = runs.cache_dir() / "gpu.lock"
        self.fd: int | None = None

    def try_acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return False
        os.ftruncate(fd, 0)
        os.write(fd, str(os.getpid()).encode())
        self.fd = fd
        return True

    def release(self) -> None:
        if self.fd is not None:
            fcntl.flock(self.fd, fcntl.LOCK_UN)
            os.close(self.fd)
            self.fd = None

    def held_elsewhere(self) -> bool:
        if self.fd is not None:
            return False
        if self.try_acquire():
            self.release()
            return False
        return True


def busy_reason(lock: GpuLock, allow: tuple[str, ...] = ()) -> str | None:
    jobs = gpu_jobs(allow)
    if jobs:
        return "GPU busy: " + "; ".join(jobs)
    if lock.held_elsewhere():
        return "another viewer scoring job holds runs/viewer/gpu.lock"
    return None


# ------------------------------------------------------------------------------------------------- core


def todo(
    set_name: str, run: str, ids: list[str], what: str
) -> tuple[list[str], set[str]]:
    """(ids that need any scoring, the subset of them that need doc scores). `what`: spans, doc or missing (both
    where missing)."""
    from authentic.viewer import runs

    have_doc = set(runs.doc_scores(set_name, run).index)
    have_spans = runs.span_ids(set_name, run)
    need_doc = (
        {i for i in ids if i not in have_doc} if what in ("doc", "missing") else set()
    )
    need_spans = (
        {i for i in ids if i not in have_spans}
        if what in ("spans", "missing")
        else set()
    )
    out = [i for i in dict.fromkeys(ids) if i in need_doc or i in need_spans]
    return out, need_doc


def load_model(run: str):
    from authentic.detectors.authentic_mlx import AuthenticMLX
    from authentic.model import train
    from authentic.viewer import runs

    train.RUNS = runs.runs_dir() / "models"  # load_run reads this constant
    return AuthenticMLX(run, f"authentic-{run}-win", windows=True)


def score_batch(
    det, set_name: str, run: str, ids: list[str], need_doc: set[str]
) -> None:
    """Score `ids` (doc scores only for those in `need_doc`; token output for all) and save them."""
    import mlx.core as mx

    from authentic.model.train import predict_tokens
    from authentic.viewer import runs, sets

    df, idx = sets.load(set_name), sets.index(set_name)
    texts = {i: df.text.iat[idx[i]] for i in ids}
    doc_ids = [i for i in ids if i in need_doc]
    doc = (
        det.score([texts[i] for i in doc_ids])
        if doc_ids
        else {"p_ai": [], "involvement": []}
    )
    views = {}
    for i in ids:
        norm = det.normalize(texts[i])
        probs, offsets = predict_tokens(det.model, det.tokenizer, norm)
        views[i] = runs.word_view(texts[i], det.normalize, probs, offsets)
    mx.clear_cache()
    save(set_name, run, doc_ids, doc, views)


def save(set_name: str, run: str, doc_ids: list[str], doc: dict, views: dict) -> None:
    """Merge into the cache files, read fresh from disk, written whole via a temporary file."""
    from authentic.viewer import runs

    if doc_ids:
        p = runs.viewer_scores_path(set_name, run)
        p.parent.mkdir(parents=True, exist_ok=True)
        new = pd.DataFrame(
            {"id": doc_ids, "p_ai": doc["p_ai"], "involvement": doc["involvement"]}
        )
        if p.exists():
            old = pd.read_parquet(p)
            new = pd.concat([old[~old.id.isin(doc_ids)], new], ignore_index=True)
        tmp = p.with_suffix(".tmp")
        new.to_parquet(tmp, index=False)
        os.replace(tmp, p)
    if views:
        sp = runs.viewer_spans_path(set_name, run)
        sp.parent.mkdir(parents=True, exist_ok=True)
        cache = pickle.loads(sp.read_bytes()) if sp.exists() else {}
        cache.update(views)
        tmp = sp.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(cache))
        os.replace(tmp, sp)


# ---------------------------------------------------------------------------------- in-viewer queue


@dataclass
class Job:
    set: str
    run: str
    ids: list[str]
    need_doc: set[str] = field(default_factory=set)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    done: int = 0
    state: str = "queued"  # queued, waiting, loading, scoring, done, failed, cancelled
    message: str = ""
    started: float | None = None
    finished: float | None = None

    def public(self) -> dict:
        return {
            "id": self.id,
            "set": self.set,
            "runs": [self.run],
            "total": len(self.ids),
            "done": self.done,
            "state": self.state,
            "message": self.message,
            "started": self.started,
            "finished": self.finished,
            "where": "viewer",
        }


class Queue:
    """A few examples at a time, on one thread inside the viewer. The model is dropped when the queue empties,
    so the viewer holds no GPU memory while idle."""

    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}
        self.q: queue.Queue[Job] = queue.Queue()
        self.lock = GpuLock()
        self._model: tuple[str, object] | None = None
        self._cancel: set[str] = set()
        threading.Thread(target=self._loop, name="viewer-scoring", daemon=True).start()

    def submit(self, set_name: str, run: str, ids: list[str]) -> Job:
        ids, need_doc = todo(set_name, run, ids[:INLINE_MAX], "missing")
        job = Job(set_name, run, ids, need_doc)
        self.jobs[job.id] = job
        if ids:
            self.q.put(job)
        else:
            job.state, job.message = "done", "nothing missing"
        return job

    def cancel(self, job_id: str) -> None:
        self._cancel.add(job_id)

    def status(self) -> list[dict]:
        return [j.public() for j in self.jobs.values()][-20:]

    def _loop(self) -> None:
        while True:
            try:
                job = self.q.get(timeout=5)
            except queue.Empty:
                if self._model is not None:
                    self._release()
                continue
            job.started = time.time()
            try:
                self._run(job)
            except Exception as e:  # noqa: BLE001 -- report it on the job, keep the worker alive
                job.state, job.message = "failed", f"{type(e).__name__}: {e}"
            finally:
                if self.q.empty():
                    self.lock.release()
            job.finished = time.time()

    def _release(self) -> None:
        import mlx.core as mx

        self._model = None
        mx.clear_cache()

    def _acquire(self, job: Job) -> bool:
        """Wait until no other GPU job runs and this queue holds the lock; False if the job was cancelled."""
        while job.id not in self._cancel:
            busy = gpu_jobs()
            if not busy and (self.lock.fd is not None or self.lock.try_acquire()):
                return True
            job.state = "waiting"
            job.message = (
                ("GPU busy: " + "; ".join(busy))
                if busy
                else "another viewer scoring job holds the lock"
            )
            time.sleep(POLL_S)
        return False

    def _run(self, job: Job) -> None:
        for b in range(0, len(job.ids), BATCH):
            if not self._acquire(job):
                job.state, job.message = "cancelled", ""
                return
            if self._model is None or self._model[0] != job.run:
                job.state, job.message = "loading", f"loading {job.run}"
                self._model = None
                self._model = (job.run, load_model(job.run))
            job.state, job.message = "scoring", ""
            ids = job.ids[b : b + BATCH]
            score_batch(self._model[1], job.set, job.run, ids, job.need_doc)
            job.done += len(ids)
        job.state = "done"


# ------------------------------------------------------------------------------------------------ bulk


def jobs_dir() -> Path:
    from authentic.viewer import runs

    return runs.cache_dir() / "jobs"


def file_jobs() -> list[dict]:
    """Bulk jobs' progress files, newest last; a running one whose process is gone is marked so."""
    out = []
    for p in sorted(jobs_dir().glob("*.json"), key=lambda p: p.stat().st_mtime)[-20:]:
        try:
            j = json.loads(p.read_text())
        except OSError, json.JSONDecodeError:
            continue
        if j.get("state") not in ("done", "failed", "cancelled") and not _alive(
            j.get("pid")
        ):
            j["state"], j["message"] = "failed", "process ended (see its .log)"
        j["where"] = "bulk"
        out.append(j)
    return out


def _alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
    except OSError, TypeError, ValueError:
        return False
    return True


def spawn(
    set_name: str, runs_: list[str], ids: list[str], what: str = "missing"
) -> dict:
    """Start a bulk job in its own process (from the page), detached from the viewer."""
    job = uuid.uuid4().hex[:8]
    d = jobs_dir()
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{job}.ids").write_text("\n".join(ids))
    from authentic.viewer import runs

    root = runs.runs_dir().parent
    cmd = [
        sys.executable,
        "-m",
        "authentic.viewer.scoring",
        "--root",
        str(root),
        "--set",
        set_name,
        "--runs",
        *runs_,
        "--what",
        what,
        "--ids-file",
        str(d / f"{job}.ids"),
        "--job",
        job,
    ]
    with open(d / f"{job}.log", "ab") as log:
        subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
    return {
        "id": job,
        "set": set_name,
        "runs": runs_,
        "total": len(ids),
        "done": 0,
        "state": "starting",
        "message": "",
        "where": "bulk",
    }


class Progress:
    def __init__(self, job: str | None, set_name: str, runs_: list[str]) -> None:
        self.path = jobs_dir() / f"{job}.json" if job else None
        self.d = {
            "id": job,
            "set": set_name,
            "runs": runs_,
            "total": 0,
            "done": 0,
            "state": "waiting",
            "message": "",
            "pid": os.getpid(),
            "started": time.time(),
            "finished": None,
        }

    def update(self, **kw) -> None:
        self.d.update(kw)
        msg = self.d["message"]
        print(
            f"[{time.strftime('%H:%M:%S', time.gmtime())}Z] {self.d['state']} {self.d['done']}/{self.d['total']}"
            + (f" {msg}" if msg else ""),
            flush=True,
        )
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.d))
            os.replace(tmp, self.path)


def _args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="python -m authentic.viewer.scoring", description=__doc__.splitlines()[0]
    )
    ap.add_argument("--set", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument(
        "--what",
        choices=["missing", "spans", "doc"],
        default="missing",
        help="missing: doc scores and token output where absent (default)",
    )
    ap.add_argument(
        "--ids-file", type=Path, help="one id per line (default: the whole set)"
    )
    ap.add_argument(
        "--where", help="pandas query on the set's frame, e.g. \"workflow == 'polish'\""
    )
    ap.add_argument("--limit", type=int)
    ap.add_argument("--root", type=Path)
    ap.add_argument(
        "--job", help="progress file name under runs/viewer/jobs/ (the page sets it)"
    )
    ap.add_argument(
        "--alongside",
        nargs="+",
        default=[],
        choices=[j for j in GPU_JOBS if j != "authentic.eval"],
        help="start even while these run (e.g. check-engine.mjs: both get slower, and the browser's timings mean "
        "nothing meanwhile)",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Wait for the GPU without looking like a GPU job, then re-run as `authentic.eval.viewer_scores`."""
    argv = sys.argv[1:] if argv is None else argv
    a = _args(argv)
    root = (a.root or viewer.find_root()).resolve()
    viewer.configure(root)
    prog = Progress(a.job, a.set, a.runs)
    lock = GpuLock()
    while reason := busy_reason(lock, tuple(a.alongside)):
        prog.update(state="waiting", message=reason)
        time.sleep(POLL_S)
    if "--root" not in argv:
        argv = [*argv, "--root", str(root)]
    os.execv(
        sys.executable, [sys.executable, "-m", "authentic.eval.viewer_scores", *argv]
    )


def run_bulk(argv: list[str] | None = None) -> None:
    """The scoring itself (`python -m authentic.eval.viewer_scores`): holds the lock and scores, run by run."""
    a = _args(sys.argv[1:] if argv is None else argv)
    viewer.configure((a.root or viewer.find_root()).resolve())
    from authentic.viewer import runs, sets

    prog = Progress(a.job, a.set, a.runs)
    lock = GpuLock()
    while not lock.try_acquire():
        prog.update(
            state="waiting",
            message="another viewer scoring job holds runs/viewer/gpu.lock",
        )
        time.sleep(POLL_S)
    df = sets.load(a.set)
    if a.where:
        df = df.query(a.where)
    ids = a.ids_file.read_text().split("\n") if a.ids_file else df.id.tolist()
    known = set(df.id)
    ids = [i for i in ids if i in known]
    plan = {r: todo(a.set, r, ids, a.what) for r in a.runs}
    if a.limit:
        plan = {r: (t[: a.limit], need) for r, (t, need) in plan.items()}
    prog.update(
        state="scoring", total=sum(len(t) for t, _ in plan.values()), message=""
    )
    done = 0
    try:
        for r, (t, need) in plan.items():
            if not t:
                continue
            prog.update(message=f"loading {r}")
            det = load_model(r)
            t0 = time.time()
            for b in range(0, len(t), BATCH):
                part = t[b : b + BATCH]
                score_batch(det, a.set, r, part, need)
                done += len(part)
                rate = (b + len(part)) / max(time.time() - t0, 1e-9)
                prog.update(done=done, message=f"{r}: {rate:.1f} texts/s")
            del det
            runs.doc_scores(
                a.set, r
            )  # fail loudly here if the cache can't be read back
    except Exception as e:
        prog.update(
            state="failed", message=f"{type(e).__name__}: {e}", finished=time.time()
        )
        raise
    finally:
        lock.release()
    prog.update(state="done", message="", finished=time.time())


if __name__ == "__main__":
    main()
