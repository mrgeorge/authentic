"""Text-generation backends, with daily quota pacing so free API tiers can be used over several days.

Every backend takes a user prompt and returns {"raw": text, "usage": {...}, "tokens": int}. Backends:

- `claude_cli`  Claude Code CLI on the logged-in subscription (test sets only; see authentic.data.workdocs)
- `anthropic`   Claude API (ANTHROPIC_API_KEY), for training data
- `openai`      OpenAI Responses API (OPENAI_API_KEY)
- `gemini`      Gemini API (GEMINI_API_KEY)
- `mlx`         a local model through mlx_lm (free; concurrent calls are batched, see `_MLXEngine`)

Quotas. Free tiers are counted per day, so each API backend can carry a `Quota`: a daily token and/or request
cap and a requests-per-minute pace. Usage is appended to a ledger (data/gen/usage.jsonl) before the run moves
on, and a request is only sent if the worst case (prompt estimate + max output tokens) still fits under today's
cap. When the cap is reached, or the provider says the daily quota is gone, `QuotaExhausted` stops the run; the
next run resumes where it stopped. Set the caps a little under the real allowance: OpenAI bills anything over
its complimentary tokens at normal rates.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from authentic import DATA_DIR

CLAUDE_SYSTEM_PROMPT = "You are Claude, a helpful AI assistant made by Anthropic."
LEDGER = DATA_DIR / "gen" / "usage.jsonl"


class GenerationError(RuntimeError):
    pass


class QuotaExhausted(GenerationError):
    """Today's allowance is used up: stop the run and resume on a later day."""


# --------------------------------------------------------------------------------------------- quotas


@dataclass
class Quota:
    name: str
    tz: str = "UTC"  # when the provider's day rolls over
    daily_tokens: int | None = None
    daily_requests: int | None = None
    rpm: int | None = None

    def day(self, now: datetime | None = None) -> str:
        return (
            (now or datetime.now(ZoneInfo(self.tz)))
            .astimezone(ZoneInfo(self.tz))
            .date()
            .isoformat()
        )


QUOTAS = {
    # OpenAI's data-sharing program: ~250k complimentary tokens/day on its larger models (check your Data Controls
    # page). Day boundary assumed UTC. Tokens past the allowance are billed, so stay under it.
    "openai-free": Quota("openai-free", tz="UTC", daily_tokens=225_000, rpm=20),
    # Paid OpenAI traffic: no daily cap here; the caller caps spend (see `generate --limit`).
    "openai-paid": Quota("openai-paid", tz="UTC", rpm=60),
    # Gemini API free tier, Flash models only. Limits differ by project: read yours in AI Studio and pass
    # --daily-requests / --rpm. Daily quotas reset at midnight Pacific.
    "gemini-free": Quota(
        "gemini-free", tz="America/Los_Angeles", daily_requests=20, rpm=5
    ),
}


class Ledger:
    """Append-only usage log shared by all runs, so caps hold across processes and restarts."""

    def __init__(self, path: Path | None = None):
        self.path = path or LEDGER
        self.lock = threading.Lock()
        self.recent: dict[str, deque] = {}

    def used(self, quota: Quota, day: str | None = None) -> tuple[int, int]:
        day = day or quota.day()
        tokens = requests = 0
        if self.path.exists():
            for ln in self.path.read_text().splitlines():
                if not ln:
                    continue
                r = json.loads(ln)
                if r["quota"] == quota.name and r["day"] == day:
                    tokens += r["tokens"]
                    requests += 1
        return tokens, requests

    def reserve(self, quota: Quota, est_tokens: int) -> None:
        """Block for the per-minute pace; raise QuotaExhausted if the request might not fit today."""
        with self.lock:
            tokens, requests = self.used(quota)
            if (
                quota.daily_tokens is not None
                and tokens + est_tokens > quota.daily_tokens
            ):
                raise QuotaExhausted(
                    f"{quota.name}: {tokens:,} of {quota.daily_tokens:,} tokens used today"
                )
            if quota.daily_requests is not None and requests >= quota.daily_requests:
                raise QuotaExhausted(
                    f"{quota.name}: {requests} of {quota.daily_requests} requests used today"
                )
            if quota.rpm:
                q = self.recent.setdefault(quota.name, deque())
                while q and time.monotonic() - q[0] > 60:
                    q.popleft()
                if len(q) >= quota.rpm:
                    time.sleep(max(0.0, 60 - (time.monotonic() - q[0])) + 0.5)
                q.append(time.monotonic())

    def record(self, quota: Quota, tokens: int, model: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "quota": quota.name,
            "day": quota.day(),
            "tokens": int(tokens),
            "model": model,
            "ts": time.time(),
        }
        with self.lock, self.path.open("a") as f:
            f.write(json.dumps(rec) + "\n")


# ------------------------------------------------------------------------------------------- backends


def claude_bin() -> str:
    """The Claude Code CLI to call: $AUTHENTIC_CLAUDE_BIN, else the newest copy bundled with the Claude desktop
    app (kept current, unlike a standalone install), else `claude` on PATH. New models need a recent CLI."""
    if env := os.environ.get("AUTHENTIC_CLAUDE_BIN"):
        return env
    bundled = sorted(
        Path.home().glob(
            "Library/Application Support/Claude/claude-code/*/*/claude.app/Contents/MacOS/claude"
        ),
        key=lambda p: tuple(int(x) for x in p.parts[-6].split(".") if x.isdigit()),
    )
    return str(bundled[-1]) if bundled else "claude"


def claude_cli(prompt: str, model: str, timeout: int = 600, **_) -> dict:
    """One single-turn request through the Claude Code CLI (billed to the logged-in subscription).

    The CLI runs from an empty temporary directory with its system prompt replaced, no tools, no MCP servers,
    no settings, skills or memory. It still adds a little account context (including the account's email),
    which is why callers scrub email addresses from the output.
    """
    with tempfile.TemporaryDirectory() as cwd:
        cmd = [
            claude_bin(), "-p", "--model", model, "--system-prompt", CLAUDE_SYSTEM_PROMPT,
            "--tools", "", "--setting-sources", "", "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
            "--disable-slash-commands", "--no-session-persistence", "--output-format", "json",
        ]  # fmt: skip
        try:
            r = subprocess.run(
                cmd,
                check=False,
                input=prompt,
                capture_output=True,
                text=True,
                cwd=cwd,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as e:
            raise GenerationError(f"CLI timed out after {timeout}s") from e
    try:
        out = json.loads(r.stdout)
    except json.JSONDecodeError as e:
        raise GenerationError(
            f"bad CLI output: {r.stdout[:300]} {r.stderr[:300]}"
        ) from e
    if out.get("is_error"):
        raise GenerationError(str(out.get("result"))[:300])
    usage = out.get("usage", {})
    return {
        "raw": out["result"],
        "usage": usage,
        "tokens": usage.get("output_tokens", 0),
    }


def anthropic_api(prompt: str, model: str, max_output_tokens: int = 4000, **_) -> dict:
    import anthropic

    client = _client("anthropic", anthropic.Anthropic)
    try:
        resp = client.messages.create(
            model=model,
            max_tokens=max_output_tokens,
            system=CLAUDE_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
    except anthropic.RateLimitError as e:
        raise GenerationError(f"rate limited: {e}") from e
    except anthropic.APIStatusError as e:
        raise GenerationError(f"{e.status_code}: {e}") from e
    if resp.stop_reason == "max_tokens":
        raise GenerationError("hit max_tokens")
    text = "".join(b.text for b in resp.content if b.type == "text")
    u = resp.usage
    return {
        "raw": text,
        "usage": {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens},
        "tokens": u.input_tokens + u.output_tokens,
    }


def openai_api(
    prompt: str,
    model: str,
    max_output_tokens: int = 4000,
    reasoning_effort: str | None = None,
    service_tier: str | None = None,
    **_,
) -> dict:
    """`service_tier="flex"` bills at Batch rates (half price) but is slower and sometimes answers 429 "resource
    unavailable" (not charged); those get longer backoff before the run gives up."""
    import openai

    client = _client("openai", lambda: openai.OpenAI(timeout=900.0))
    kw = {"reasoning": {"effort": reasoning_effort}} if reasoning_effort else {}
    if service_tier:
        kw["service_tier"] = service_tier
    attempts = 6 if service_tier == "flex" else 3
    for attempt in range(attempts):
        try:
            resp = client.responses.create(
                model=model, input=prompt, max_output_tokens=max_output_tokens, **kw
            )
            break
        except openai.RateLimitError as e:
            if "insufficient_quota" in str(e) or attempt == attempts - 1:
                raise QuotaExhausted(f"openai: {e}") from e
            time.sleep(30 * (attempt + 1))
        except openai.APIStatusError as e:
            raise GenerationError(f"{e.status_code}: {e}") from e
    if resp.status == "incomplete":
        raise GenerationError(f"incomplete: {resp.incomplete_details}")
    u = resp.usage
    reasoning = (
        u.output_tokens_details.reasoning_tokens if u.output_tokens_details else 0
    )
    return {
        "raw": resp.output_text,
        "usage": {
            "input_tokens": u.input_tokens,
            "output_tokens": u.output_tokens,
            "reasoning_tokens": reasoning,
        },
        "tokens": u.total_tokens,
    }


def gemini_api(
    prompt: str,
    model: str,
    max_output_tokens: int = 8000,
    thinking_level: str | None = None,
    **_,
) -> dict:
    from google import genai
    from google.genai import errors, types

    client = _client(
        "gemini", lambda: genai.Client(http_options=types.HttpOptions(timeout=180_000))
    )
    config = types.GenerateContentConfig(
        max_output_tokens=max_output_tokens,
        thinking_config=types.ThinkingConfig(thinking_level=thinking_level)
        if thinking_level
        else None,
    )
    for attempt in range(3):
        try:
            resp = client.models.generate_content(
                model=model, contents=prompt, config=config
            )
            break
        except errors.ClientError as e:
            if e.code != 429:
                raise GenerationError(f"{e.code}: {e}") from e
            if "PerDay" in str(e) or "per day" in str(e).lower() or attempt == 2:
                raise QuotaExhausted(f"gemini: {e}") from e
            time.sleep(60)
        except (
            errors.ServerError
        ) as e:  # 503 "high demand": every attempt spends free-tier quota, so wait long
            if attempt == 2:
                raise GenerationError(f"{e.code}: {e}") from e
            time.sleep(180)
        except (TimeoutError, OSError) as e:
            raise GenerationError(f"gemini: {type(e).__name__}: {e}") from e
        except Exception as e:  # httpx timeouts surface as their own exception types
            if "timeout" not in type(e).__name__.lower():
                raise
            raise GenerationError(f"gemini timeout: {e}") from e
    text = resp.text
    if not text:
        reason = (
            resp.candidates[0].finish_reason if resp.candidates else "no candidates"
        )
        raise GenerationError(f"empty response: {reason}")
    m = resp.usage_metadata
    usage = {
        "input_tokens": m.prompt_token_count or 0,
        "output_tokens": m.candidates_token_count or 0,
        "reasoning_tokens": m.thoughts_token_count or 0,
    }
    return {
        "raw": text,
        "usage": usage,
        # Aliases can point at a newer build (a 3.5 Flash request was billed against 3.6 Flash's quota).
        "model_version": getattr(resp, "model_version", None),
        "tokens": m.total_token_count or sum(usage.values()),
    }


class _MLXEngine:
    """Continuous batching for one local model (mlx_lm.BatchGenerator).

    Callers on any thread submit a prompt and block on their own result. One engine thread owns the model and
    steps every in-flight sequence together, adding new prompts as they arrive, so a finished document's slot
    is refilled at once. Decoding on Apple silicon is bound by memory bandwidth (each token reads all active
    weights), so sharing one weight read across many sequences multiplies throughput.
    """

    def __init__(self, model: str, slots: int, temp: float, top_p: float):
        self.key = (model, slots, temp, top_p)
        self.slots, self.temp, self.top_p = slots, temp, top_p
        self.inbox: queue.Queue = queue.Queue()
        self.ready = threading.Event()
        self.load_error: BaseException | None = None
        # MLX arrays and streams belong to the thread that made them, so the engine thread loads the model too.
        threading.Thread(
            target=self._loop, args=(model,), daemon=True, name=f"mlx:{model}"
        ).start()
        self.ready.wait()
        if self.load_error:
            raise GenerationError(f"mlx: could not load {model}: {self.load_error}")

    def close(self) -> None:
        """Stop the engine thread once in-flight work drains, releasing the model's memory."""
        self.inbox.put(None)

    def submit(self, tokens: list[int], max_tokens: int) -> Future:
        fut: Future = Future()
        self.inbox.put((tokens, max_tokens, fut))
        return fut

    def _loop(self, model: str) -> None:
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.generate import BatchGenerator
        from mlx_lm.sample_utils import make_sampler

        try:
            # Mistral tokenizers on the Hub ship a pre-tokenizer regex that transformers flags as wrong.
            tok_cfg = {"fix_mistral_regex": True} if "inistral" in model else {}
            self.model, self.tok = load(model, tokenizer_config=tok_cfg)
            # Bound MLX's buffer cache, or freed KV-cache buffers pile up until the machine swaps.
            mx.set_cache_limit(2 * 1024**3)
        except Exception as e:  # noqa: BLE001  (reported to the caller waiting in __init__)
            self.load_error = e
            self.ready.set()
            return
        self.ready.set()
        sampler = make_sampler(temp=self.temp, top_p=self.top_p)

        def new_gen():
            return BatchGenerator(
                self.model,
                stop_tokens=[[t] for t in self.tok.eos_token_ids],
                sampler=sampler,
                completion_batch_size=self.slots,
                prefill_batch_size=min(self.slots, 8),
            )

        gen = new_gen()
        active: dict[int, tuple[Future, list[int]]] = {}
        steps = 0
        while True:
            new = [] if active else [self.inbox.get()]  # idle: wait for work
            while True:
                try:
                    new.append(self.inbox.get_nowait())
                except queue.Empty:
                    break
            if None in new:  # closed
                for item in new:
                    if item is not None:
                        item[2].set_exception(GenerationError("mlx: engine closed"))
                for fut, _ in active.values():
                    fut.set_exception(GenerationError("mlx: engine closed"))
                del self.model, gen
                mx.clear_cache()
                return
            try:
                if new:
                    uids = gen.insert([t for t, _, _ in new], [m for _, m, _ in new])
                    active.update(
                        {u: (f, []) for u, (_, _, f) in zip(uids, new, strict=True)}
                    )
                for r in gen.next_generated():
                    fut, toks = active[r.uid]
                    # "stop" means the token is the end-of-sequence marker itself.
                    if r.finish_reason != "stop":
                        toks.append(r.token)
                    if r.finish_reason is not None:
                        del active[r.uid]
                        fut.set_result(toks)
            # The engine thread must survive: fail what's in flight (a later run retries those rows).
            except Exception as e:  # noqa: BLE001
                for fut, _ in active.values():
                    fut.set_exception(GenerationError(f"mlx: {e}"))
                active.clear()
                gen = new_gen()
            steps += 1
            if steps % 256 == 0:
                mx.clear_cache()


_MLX: dict[str, _MLXEngine] = {}
_MLX_LOCK = threading.Lock()


def mlx_local(
    prompt: str,
    model: str,
    max_output_tokens: int = 2000,
    temp: float = 0.8,
    top_p: float = 0.95,
    slots: int = 1,
    **_,
) -> dict:
    """A local model through mlx_lm, batched across concurrent callers: run up to `slots` calls at once (one
    per worker thread) and they share each decoding step. Thinking is off (Gemma 4) or low (gpt-oss), as in
    authentic.data.mirrors."""
    from authentic.data.mirrors import _final_text

    with _MLX_LOCK:
        eng = _MLX.get(model)
        if eng is None or eng.key != (model, slots, temp, top_p):
            for old in _MLX.values():  # one model in memory at a time
                old.close()
            _MLX.clear()
            eng = _MLX[model] = _MLXEngine(model, slots, temp, top_p)
    kw = (
        {"reasoning_effort": "low"}
        if "gpt-oss" in model
        else {"enable_thinking": False}
        if "gemma" in model
        else {}
    )
    chat = eng.tok.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True, **kw
    )
    if isinstance(chat, str):
        chat = eng.tok.encode(chat, add_special_tokens=False)
    toks = eng.submit(list(chat), max_output_tokens).result()
    raw = eng.tok.decode(toks)
    return {
        "raw": _final_text(raw),
        "usage": {"output_tokens": len(toks)},
        "tokens": len(toks),
    }


BACKENDS = {
    "claude_cli": claude_cli,
    "anthropic": anthropic_api,
    "openai": openai_api,
    "gemini": gemini_api,
    "mlx": mlx_local,
}

_KEY_ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
}
_CLIENTS: dict[str, object] = {}


def _client(provider: str, factory):
    if provider not in _CLIENTS:
        if not os.environ.get(_KEY_ENV[provider]):
            raise GenerationError(
                f"set {_KEY_ENV[provider]} in your shell to use the {provider} backend"
            )
        _CLIENTS[provider] = factory()
    return _CLIENTS[provider]


def list_models(provider: str) -> list[str]:
    """Model ids the key can use, to confirm names (e.g. which Gemini Flash is current) before a run."""
    if provider == "openai":
        import openai

        return sorted(m.id for m in _client("openai", openai.OpenAI).models.list())
    if provider == "gemini":
        from google import genai

        return sorted(m.name for m in _client("gemini", genai.Client).models.list())
    if provider == "anthropic":
        import anthropic

        return sorted(
            m.id for m in _client("anthropic", anthropic.Anthropic).models.list()
        )
    raise ValueError(provider)
