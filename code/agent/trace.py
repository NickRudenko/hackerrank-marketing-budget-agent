"""Per-case trace: every tool call, model call and decision step, as JSONL."""
from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path


def stable_hash(obj) -> str:
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class Tracer:
    def __init__(self, case_id: str, trace_dir: Path | None = None):
        self.case_id = case_id
        self.trace_dir = trace_dir
        self.events: list[dict] = []
        self._lock = threading.Lock()
        self._seq = 0

    def log(self, kind: str, **fields) -> dict:
        with self._lock:
            self._seq += 1
            ev = {"seq": self._seq, "ts": now_iso(), "case_id": self.case_id, "kind": kind, **fields}
            self.events.append(ev)
            return ev

    def tool(self, name: str, args: dict, result) -> None:
        n = len(result) if isinstance(result, (list, tuple, dict)) else None
        self.log("tool_call", tool=name, args=args, result_hash=stable_hash(result), result_size=n)

    def tools_called(self) -> list[str]:
        return [e["tool"] for e in self.events if e["kind"] == "tool_call"]

    def write(self) -> Path | None:
        if not self.trace_dir:
            return None
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        path = self.trace_dir / f"{self.case_id}.jsonl"
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            for ev in self.events:
                fh.write(json.dumps(ev, ensure_ascii=False, default=str) + "\n")
        return path
