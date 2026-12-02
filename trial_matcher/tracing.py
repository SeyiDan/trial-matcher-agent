"""Minimal tracing: every step the system takes becomes one JSON line.

A trace file answers "what did the agent do, how long did it take, what did it cost, and
where did it fail" without any external service. Spans nest via a parent id, so a single
patient run shows its tool calls and model calls underneath it.
"""

from __future__ import annotations

import contextvars
import json
import threading
import time
import traceback
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

_current_span: contextvars.ContextVar[str | None] = contextvars.ContextVar("span", default=None)


class Tracer:
    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._lock = threading.Lock()
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)

    def _write(self, record: dict[str, Any]) -> None:
        if not self.path:
            return
        line = json.dumps(record, default=str)
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    @contextmanager
    def span(self, name: str, **attrs: Any) -> Iterator[dict[str, Any]]:
        """Time a block. Callers add result attributes by writing into the yielded dict."""
        span_id = uuid.uuid4().hex[:12]
        parent = _current_span.get()
        token = _current_span.set(span_id)
        start = time.perf_counter()
        out: dict[str, Any] = {}
        status, error = "ok", None
        try:
            yield out
        except BaseException as exc:  # record, then re-raise
            status = "error"
            error = f"{type(exc).__name__}: {exc}"
            out.setdefault("traceback", traceback.format_exc(limit=3))
            raise
        finally:
            _current_span.reset(token)
            self._write(
                {
                    "span": span_id,
                    "parent": parent,
                    "name": name,
                    "ts": time.time(),
                    "duration_ms": round((time.perf_counter() - start) * 1000, 1),
                    "status": status,
                    "error": error,
                    **attrs,
                    **out,
                }
            )

    def event(self, name: str, **attrs: Any) -> None:
        self._write({"event": name, "parent": _current_span.get(), "ts": time.time(), **attrs})


NULL_TRACER = Tracer(None)
