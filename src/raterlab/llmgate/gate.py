"""llmgate: a thin, auditable wrapper around CLI-hosted models.

Backends shell out to agent CLIs rather than raw HTTP APIs (that is what this
environment provides): ``codex exec`` (OpenAI), ``agent -p`` (Cursor), and
``claude -p`` (Anthropic). Every call goes through:

- a disk cache keyed on the sha256 of (backend, model, prompt) — reruns are
  free and byte-identical, and the cache doubles as the published trace set
- a retry loop (3 attempts, exponential backoff)
- a JSONL trace log with prompt, response, token usage, latency, and caller
  tags
- a cost meter (token totals per backend, where the CLI reports them)

Designed to be vendored: no imports from the rest of raterlab.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path


class GateError(RuntimeError):
    pass


@dataclass
class Request:
    backend: str  # codex | cursor | claude
    model: str
    prompt: str
    tags: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        payload = json.dumps(
            {"backend": self.backend, "model": self.model, "prompt": self.prompt},
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()


@dataclass
class Response:
    text: str
    cached: bool
    latency_s: float
    tokens: dict | None = None  # {"input": int, "output": int} when reported


def _run(cmd: list[str], timeout: int, cwd: str) -> str:
    # stdin must be closed: codex exec (and possibly others) reads a non-tty
    # stdin to EOF as piped input and blocks forever on an open handle
    proc = subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd,
        stdin=subprocess.DEVNULL,
    )
    if proc.returncode != 0:
        raise GateError(
            f"{cmd[0]} exited {proc.returncode}: {proc.stderr.strip()[-500:]}"
        )
    return proc.stdout


def _call_codex(model: str, prompt: str, timeout: int, cwd: str) -> tuple[str, dict | None]:
    out = _run(
        [
            "codex", "exec", "--skip-git-repo-check", "--ephemeral",
            "-s", "read-only", "--json", "-m", model,
            "-c", 'model_reasoning_effort="low"', prompt,
        ],
        timeout, cwd,
    )
    text, tokens = "", None
    for line in out.splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "item.completed" and ev.get("item", {}).get("type") == "agent_message":
            text = ev["item"].get("text", "")
        if ev.get("type") == "turn.completed" and "usage" in ev:
            u = ev["usage"]
            tokens = {"input": u.get("input_tokens"), "output": u.get("output_tokens")}
    return text, tokens


def _call_cursor(model: str, prompt: str, timeout: int, cwd: str) -> tuple[str, dict | None]:
    out = _run(
        ["agent", "-p", prompt, "--model", model, "--output-format", "text", "-f"],
        timeout, cwd,
    )
    return out.strip(), None


def _call_claude(model: str, prompt: str, timeout: int, cwd: str) -> tuple[str, dict | None]:
    out = _run(
        ["claude", "-p", prompt, "--model", model, "--output-format", "json"],
        timeout, cwd,
    )
    payload = json.loads(out)
    if payload.get("is_error"):
        raise GateError(f"claude error: {str(payload.get('result'))[:300]}")
    u = payload.get("usage") or {}
    tokens = None
    if u:
        tokens = {
            "input": (u.get("input_tokens") or 0)
            + (u.get("cache_read_input_tokens") or 0)
            + (u.get("cache_creation_input_tokens") or 0),
            "output": u.get("output_tokens"),
        }
    return payload.get("result", ""), tokens


_BACKENDS = {"codex": _call_codex, "cursor": _call_cursor, "claude": _call_claude}


class Gate:
    def __init__(self, cache_dir: str | Path, trace_path: str | Path | None = None,
                 timeout: int = 300, retries: int = 3):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.trace_path = Path(trace_path) if trace_path else None
        self.timeout = timeout
        self.retries = retries
        self._lock = threading.Lock()
        self._meter: dict[str, dict] = {}
        # subprocesses run in an empty scratch dir so agent CLIs load no
        # project context (CLAUDE.md / AGENTS.md) into the rating prompt
        self._scratch = tempfile.mkdtemp(prefix="llmgate-")

    def call(self, req: Request) -> Response:
        cache_file = self.cache_dir / f"{req.key}.json"
        if cache_file.exists():
            payload = json.loads(cache_file.read_text())
            resp = Response(payload["text"], True, 0.0, payload.get("tokens"))
            self._record(req, resp)
            return resp

        if req.backend not in _BACKENDS:
            raise GateError(f"unknown backend: {req.backend}")
        fn = _BACKENDS[req.backend]
        last_err: Exception | None = None
        for attempt in range(self.retries):
            t0 = time.time()
            try:
                text, tokens = fn(req.model, req.prompt, self.timeout, self._scratch)
                if not text.strip():
                    raise GateError("empty response")
                resp = Response(text, False, time.time() - t0, tokens)
                tmp = cache_file.with_suffix(".tmp")
                tmp.write_text(json.dumps(
                    {"backend": req.backend, "model": req.model,
                     "prompt": req.prompt, "text": text, "tokens": tokens}
                ))
                tmp.rename(cache_file)
                self._record(req, resp)
                return resp
            except (GateError, subprocess.TimeoutExpired, json.JSONDecodeError) as e:
                last_err = e
                time.sleep(2 ** attempt)
        raise GateError(f"{req.backend}/{req.model} failed after {self.retries} tries: {last_err}")

    def _record(self, req: Request, resp: Response) -> None:
        with self._lock:
            m = self._meter.setdefault(
                f"{req.backend}/{req.model}",
                {"calls": 0, "cached": 0, "input_tokens": 0, "output_tokens": 0},
            )
            m["calls"] += 1
            m["cached"] += int(resp.cached)
            if resp.tokens and not resp.cached:
                m["input_tokens"] += resp.tokens.get("input") or 0
                m["output_tokens"] += resp.tokens.get("output") or 0
            if self.trace_path:
                with self.trace_path.open("a") as f:
                    f.write(json.dumps({
                        "ts": time.time(), "key": req.key,
                        "backend": req.backend, "model": req.model,
                        "tags": req.tags, "cached": resp.cached,
                        "latency_s": round(resp.latency_s, 2),
                        "tokens": resp.tokens,
                        "prompt": req.prompt, "response": resp.text,
                    }) + "\n")

    @property
    def meter(self) -> dict:
        with self._lock:
            return {k: dict(v) for k, v in self._meter.items()}
