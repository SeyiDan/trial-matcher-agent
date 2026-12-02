"""LLM backends. The real one runs Claude through the Claude Agent SDK; tests use a fake.

`AgentSDKBackend.complete` makes one structured-output call: no built-in tools, no
filesystem settings, JSON that must match a schema. Transient failures (rate limits,
overloaded, network) are retried with backoff; anything else comes back as an error
result instead of an exception, so a batch keeps going.
"""

from __future__ import annotations

import asyncio
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

MODELS = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5", "opus": "claude-opus-5-5"}


@dataclass
class LLMResult:
    model: str
    data: dict[str, Any] | None
    latency_ms: float
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    attempts: int = 1
    error: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.error is None and self.data is not None


class LLMBackend(Protocol):
    async def complete(
        self, *, model: str, system: str, prompt: str, schema: dict[str, Any], effort: str | None = None
    ) -> LLMResult: ...


TRANSIENT_MARKERS = ("429", "529", "overloaded", "rate limit", "rate_limit", "timeout", "temporarily", "ECONNRESET")


class AgentSDKBackend:
    def __init__(self, max_retries: int = 3, base_delay: float = 4.0, cli_path: str | None = None) -> None:
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.cli_path = cli_path or os.environ.get("TRIAL_MATCHER_CLI_PATH")

    async def complete(
        self, *, model: str, system: str, prompt: str, schema: dict[str, Any], effort: str | None = None
    ) -> LLMResult:
        from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query

        model_id = MODELS.get(model, model)
        opts = ClaudeAgentOptions(
            model=model_id,
            system_prompt=system,
            tools=[],  # no built-in tools: this call only reads and judges
            setting_sources=[],  # isolation: ignore the user's CLAUDE.md, hooks, settings
            strict_mcp_config=True,  # and the user's MCP servers / account connectors, which
            env={"ENABLE_CLAUDEAI_MCP_SERVERS": "false"},  # otherwise add ~300K tokens per call
            max_turns=3,
            output_format={"type": "json_schema", "schema": schema},
            effort=effort,
            cli_path=self.cli_path,
        )
        start = time.perf_counter()
        last_error = "no result"
        for attempt in range(1, self.max_retries + 2):
            try:
                result: Any = None
                async for msg in query(prompt=prompt, options=opts):
                    if isinstance(msg, ResultMessage):
                        result = msg
                if result is None:
                    last_error = "no ResultMessage"
                elif result.is_error or result.structured_output is None:
                    last_error = f"{result.subtype}: {result.errors or result.result or 'no structured output'}"
                else:
                    usage = result.usage or {}
                    return LLMResult(
                        model=model_id,
                        data=result.structured_output,
                        latency_ms=(time.perf_counter() - start) * 1000,
                        cost_usd=result.total_cost_usd or 0.0,
                        input_tokens=int(usage.get("input_tokens", 0))
                        + int(usage.get("cache_read_input_tokens", 0))
                        + int(usage.get("cache_creation_input_tokens", 0)),
                        output_tokens=int(usage.get("output_tokens", 0)),
                        attempts=attempt,
                        usage=usage,
                    )
            except Exception as exc:  # SDK raises on CLI/auth/process errors
                last_error = f"{type(exc).__name__}: {exc}"
                if "authenticate" in last_error.lower() or "not found" in last_error.lower():
                    break  # retrying will not fix a login or install problem
            transient = any(m.lower() in last_error.lower() for m in TRANSIENT_MARKERS)
            # Transient errors get the full retry budget with backoff; anything else
            # (e.g. malformed output) gets a single immediate retry.
            if attempt > self.max_retries or (not transient and attempt >= 2):
                break
            if transient:
                await asyncio.sleep(self.base_delay * 2 ** (attempt - 1) + random.uniform(0, 1))
        return LLMResult(
            model=model_id,
            data=None,
            latency_ms=(time.perf_counter() - start) * 1000,
            attempts=attempt,
            error=last_error[:500],
        )


class FakeBackend:
    """Deterministic stand-in for tests: `responder(model, prompt)` returns the JSON data,
    or raises to simulate a failed call."""

    def __init__(self, responder) -> None:
        self.responder = responder
        self.calls: list[tuple[str, str]] = []

    async def complete(self, *, model, system, prompt, schema, effort=None) -> LLMResult:
        self.calls.append((model, prompt))
        try:
            data = self.responder(model, prompt)
            return LLMResult(model=MODELS.get(model, model), data=data, latency_ms=1.0, cost_usd=0.001,
                             input_tokens=100, output_tokens=20)
        except Exception as exc:
            return LLMResult(model=MODELS.get(model, model), data=None, latency_ms=1.0, error=str(exc))
