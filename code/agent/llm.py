"""Model calls through the Claude Code CLI (`claude -p`), with minimal overhead.

- Minimal flags (see docs/DESIGN.md): our own system prompt, no tools (or Read only for
  media), no MCP, no settings, no slash commands, no session persistence, run from an
  empty temp working directory so no CLAUDE.md or project context is loaded.
- Every response is cached on disk, keyed by SHA-256 of the full request, so reruns are
  reproducible and free. Cache hits are recorded with the original usage.
- Usage from every call is appended to a JSONL usage log for evaluation/usage_report.md.
- Account metadata (credential expiry, session ids) is stripped before anything is stored.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from .trace import now_iso

STRIP_KEYS = {"credential_expires_at", "session_id", "uuid", "input_attachments_detail",
              "request_build_detail", "tool_schema_build_detail", "message_normalization_detail"}
USAGE_FIELDS = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")


_USAGE_LOCK = threading.Lock()  # shared by every client writing a usage log


class LLMUnavailable(RuntimeError):
    pass


class LLM:
    def __init__(self, model: str = "sonnet", cache_dir: Path | None = None, usage_log: Path | None = None,
                 enabled: bool = True, timeout: int = 600, retries: int = 3, offline_cache_only: bool = False):
        self.model = model
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.usage_log = Path(usage_log) if usage_log else None
        self.enabled = enabled and shutil.which("claude") is not None
        self.timeout = timeout
        self.retries = retries
        self.offline_cache_only = offline_cache_only
        self._lock = threading.Lock()
        self._workdir = Path(tempfile.mkdtemp(prefix="campaign-agent-cwd-"))
        self._mcp = self._workdir.parent / f"{self._workdir.name}-mcp.json"
        self._mcp.write_text('{"mcpServers":{}}', encoding="utf-8")

    # ------------------------------------------------------------------
    def _key(self, payload: dict) -> str:
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()

    def _cache_get(self, key: str):
        if not self.cache_dir:
            return None
        p = self.cache_dir / "llm" / key[:2] / f"{key}.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return None

    def _cache_put(self, key: str, obj: dict):
        if not self.cache_dir:
            return
        p = self.cache_dir / "llm" / key[:2] / f"{key}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(p)

    def _log_usage(self, rec: dict):
        if not self.usage_log:
            return
        self.usage_log.parent.mkdir(parents=True, exist_ok=True)
        with _USAGE_LOCK, open(self.usage_log, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------
    def call(self, *, purpose: str, system: str, prompt: str, schema: dict | None = None,
             read_dirs: list[str] | None = None, case_id: str = "", tracer=None, file_hashes: list[str] | None = None,
             key_prompt: str | None = None) -> dict:
        """Returns {"ok", "data", "text", "usage", "cache_hit", "error", "model"}.
        key_prompt: location-independent stand-in for a prompt that names absolute file paths, so the
        response cache still hits when the code runs from another directory."""
        payload = {"model": self.model, "system": system, "prompt": key_prompt if key_prompt is not None else prompt,
                   "schema": schema, "read": bool(read_dirs), "files": file_hashes or []}
        key = self._key(payload)
        cached = self._cache_get(key)
        if cached is not None:
            res = {**cached, "cache_hit": True}
            self._record(purpose, case_id, tracer, res, key)
            return res
        if not self.enabled or self.offline_cache_only:
            res = {"ok": False, "data": None, "text": None, "usage": {}, "cache_hit": False, "model": None,
                   "error": "model unavailable" if not self.enabled else "cache miss in offline mode"}
            self._record(purpose, case_id, tracer, res, key)
            return res
        cmd = ["claude", "-p", "--model", self.model, "--output-format", "json",
               "--system-prompt", system,
               "--strict-mcp-config", "--mcp-config", str(self._mcp),
               "--setting-sources", "", "--disable-slash-commands", "--no-session-persistence",
               "--exclude-dynamic-system-prompt-sections"]
        if read_dirs:
            cmd += ["--tools", "Read", "--allowedTools", "Read"]
            for d in read_dirs:
                cmd += ["--add-dir", d]
        else:
            cmd += ["--tools", ""]
        if schema is not None:
            cmd += ["--json-schema", json.dumps(schema)]
        last_err = None
        for attempt in range(1, self.retries + 1):
            t0 = time.time()
            try:
                proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=self._workdir,
                                      timeout=self.timeout, env={**os.environ, "NO_COLOR": "1"})
                raw = json.loads(proc.stdout) if proc.stdout.strip().startswith("{") else None
            except (subprocess.TimeoutExpired, json.JSONDecodeError) as e:
                raw, last_err = None, f"{type(e).__name__}: {e}"[:300]
            if raw is not None and not raw.get("is_error"):
                raw = {k: v for k, v in raw.items() if k not in STRIP_KEYS}
                data = raw.get("structured_output")
                if schema is not None and data is None:
                    try:
                        data = json.loads(raw.get("result") or "")
                    except json.JSONDecodeError:
                        data = None
                usage = {k: raw.get("usage", {}).get(k, 0) for k in USAGE_FIELDS}
                usage["cost_usd"] = raw.get("total_cost_usd", 0)
                usage["num_turns"] = raw.get("num_turns")
                usage["duration_ms"] = int((time.time() - t0) * 1000)
                models = list((raw.get("modelUsage") or {}).keys())
                res = {"ok": data is not None or schema is None, "data": data, "text": raw.get("result"),
                       "usage": usage, "model": models[0] if models else self.model, "cache_hit": False,
                       "error": None if (data is not None or schema is None) else "no structured output",
                       "model_usage": raw.get("modelUsage")}
                if res["ok"]:
                    self._cache_put(key, {k: v for k, v in res.items() if k != "cache_hit"})
                    self._record(purpose, case_id, tracer, res, key)
                    return res
                last_err = res["error"]
            elif raw is not None:
                last_err = (raw.get("result") or "model error")[:300]
                if "authenticate" in last_err.lower() or "login" in last_err.lower():
                    self.enabled = False
                    break
            else:
                last_err = last_err or (proc.stderr or "no output")[:300]
            time.sleep(min(30, 3 * attempt ** 2))
        res = {"ok": False, "data": None, "text": None, "usage": {}, "cache_hit": False, "model": None,
               "error": last_err}
        self._record(purpose, case_id, tracer, res, key)
        return res

    def _record(self, purpose, case_id, tracer, res, key):
        rec = {"ts": now_iso(), "case_id": case_id, "purpose": purpose, "model": res.get("model"),
               "cache_hit": res.get("cache_hit", False), "ok": res.get("ok"), "error": res.get("error"),
               "request_key": key[:16], **{k: res.get("usage", {}).get(k) for k in (*USAGE_FIELDS, "cost_usd", "num_turns", "duration_ms")}}
        self._log_usage(rec)
        if tracer is not None:
            tracer.log("model_call", **{k: v for k, v in rec.items() if k not in ("ts", "case_id")})
