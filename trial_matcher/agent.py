"""The trial-matching agent: patient description in, ranked trials with cited reasons out.

The orchestrator (a Claude model running in the Claude Agent SDK) decides what to search
for, which trials to look at, and when it has enough. It can only act through three MCP
tools defined here:

  search_trials      -> query ClinicalTrials.gov by condition
  get_trial          -> read one trial's details
  check_eligibility  -> run the routed checker (Haiku first, Sonnet if unsure)

Guard rails live in the tools, not the prompt: a per-run budget caps eligibility checks,
and every tool failure comes back to the agent as an error message it can react to.

Usage:
    python -m trial_matcher.agent --patient-file examples/patient.txt
    python -m trial_matcher.agent --trec-topic 5
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from pathlib import Path
from typing import Any

from .checker import RoutedChecker
from .ctgov import CTGovClient, CTGovError, Trial
from .llm import MODELS, AgentSDKBackend, LLMBackend
from .tracing import Tracer

ROOT = Path(__file__).resolve().parent.parent

ORCHESTRATOR_PROMPT = """You help a research coordinator find clinical trials for one patient.
Work in steps:
1. Read the patient description and identify the main condition(s) and key facts (age, sex, stage,
   prior treatments).
2. Call search_trials for the main condition (try one or two alternative phrasings if results are
   poor). Searches return recruiting trials only.
3. Pick the most promising candidates from the titles and conditions and call check_eligibility on
   each. You have a limited budget of eligibility checks; spend it on plausible trials.
4. If a tool returns an error, adapt: retry once with different input, or move on. Never invent a
   trial or a verdict a tool did not return.
5. Finish with the matches ranked best first: eligible trials first, then by confidence.

This is a research demo, not medical advice."""

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "conditions_identified": {"type": "array", "items": {"type": "string"}},
        "matches": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "nct_id": {"type": "string"},
                    "title": {"type": "string"},
                    "verdict": {"type": "string", "enum": ["eligible", "excluded", "not_relevant"]},
                    "confidence": {"type": "number"},
                    "key_reasons": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["nct_id", "verdict", "confidence", "key_reasons"],
                "additionalProperties": False,
            },
        },
        "notes": {"type": "string"},
    },
    "required": ["conditions_identified", "matches", "notes"],
    "additionalProperties": False,
}


def _text(payload: Any, is_error: bool = False) -> dict[str, Any]:
    text = payload if isinstance(payload, str) else json.dumps(payload, indent=1)
    out: dict[str, Any] = {"content": [{"type": "text", "text": text}]}
    if is_error:
        out["is_error"] = True
    return out


class MatchSession:
    """Holds per-run state the tools share: the patient, the registry client, the budget,
    and every verdict produced (so the final answer can be checked against tool output)."""

    def __init__(self, patient: str, ctgov: CTGovClient, checker: RoutedChecker, tracer: Tracer,
                 max_checks: int = 10) -> None:
        self.patient, self.ctgov, self.checker, self.tracer = patient, ctgov, checker, tracer
        self.max_checks = max_checks
        self.checks_used = 0
        self.trials: dict[str, Trial] = {}
        self.verdicts: dict[str, dict[str, Any]] = {}

    async def _trial(self, nct_id: str) -> Trial | None:
        nct_id = nct_id.strip().upper()
        if nct_id not in self.trials:
            trial = await self.ctgov.get_trial(nct_id)
            if trial is None:
                return None
            self.trials[nct_id] = trial
        return self.trials[nct_id]

    def build_server(self):
        from claude_agent_sdk import create_sdk_mcp_server, tool

        session = self

        @tool("search_trials", "Search ClinicalTrials.gov for recruiting trials by condition. "
              "Returns up to max_results trials (id, title, conditions).",
              {"type": "object",
               "properties": {"condition": {"type": "string"},
                              "extra_terms": {"type": "string"},
                              "max_results": {"type": "integer"}},
               "required": ["condition"]})
        async def search_trials(args: dict[str, Any]) -> dict[str, Any]:
            with session.tracer.span("tool.search_trials", condition=args.get("condition")) as out:
                try:
                    trials = await session.ctgov.search_trials(
                        args["condition"], args.get("extra_terms"), page_size=int(args.get("max_results") or 15))
                except CTGovError as exc:
                    out["tool_error"] = str(exc)
                    return _text(f"search failed: {exc}. Try again later or rephrase.", is_error=True)
                for t in trials:
                    session.trials[t.nct_id] = t
                out["results"] = len(trials)
                if not trials:
                    return _text("No recruiting trials found. Try a broader or alternative condition name.")
                return _text([{"nct_id": t.nct_id, "title": t.title, "conditions": t.conditions[:5]}
                              for t in trials])

        @tool("get_trial", "Get one trial's details, including its full eligibility criteria.",
              {"nct_id": str})
        async def get_trial(args: dict[str, Any]) -> dict[str, Any]:
            with session.tracer.span("tool.get_trial", nct_id=args.get("nct_id")) as out:
                try:
                    trial = await session._trial(args["nct_id"])
                except CTGovError as exc:
                    out["tool_error"] = str(exc)
                    return _text(f"fetch failed: {exc}", is_error=True)
                if trial is None:
                    return _text(f"{args['nct_id']} not found in ClinicalTrials.gov", is_error=True)
                return _text(trial.to_prompt_text(max_criteria_chars=6000))

        @tool("check_eligibility", "Check the current patient against one trial's criteria. "
              "Returns verdict (eligible / excluded / not_relevant), confidence and the quoted "
              "criteria that decided it. Uses one unit of the check budget.", {"nct_id": str})
        async def check_eligibility(args: dict[str, Any]) -> dict[str, Any]:
            nct_id = args["nct_id"].strip().upper()
            with session.tracer.span("tool.check_eligibility", nct_id=nct_id) as out:
                if nct_id in session.verdicts:
                    return _text(session.verdicts[nct_id])
                if session.checks_used >= session.max_checks:
                    out["tool_error"] = "budget_exhausted"
                    return _text(f"Check budget used up ({session.max_checks}). Finish with the "
                                 "verdicts you have.", is_error=True)
                try:
                    trial = await session._trial(nct_id)
                except CTGovError as exc:
                    out["tool_error"] = str(exc)
                    return _text(f"could not load trial: {exc}", is_error=True)
                if trial is None:
                    return _text(f"{nct_id} not found", is_error=True)
                session.checks_used += 1
                routed = await session.checker.check(session.patient, trial)
                v = routed.final
                if not v.ok:
                    out["tool_error"] = v.error
                    return _text(f"eligibility check failed: {v.error}", is_error=True)
                result = {"nct_id": nct_id, "title": trial.title, "verdict": v.verdict,
                          "confidence": round(v.confidence, 2), "model": v.model,
                          "escalated": routed.escalated, "criteria": v.criteria[:6],
                          "rationale": v.rationale}
                session.verdicts[nct_id] = result
                out.update(verdict=v.verdict, escalated=routed.escalated)
                return _text(result)

        return create_sdk_mcp_server(name="trials", version="0.1.0",
                                     tools=[search_trials, get_trial, check_eligibility])


def ground_matches(final: dict[str, Any], verdicts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Keep only matches backed by a real check_eligibility result, and overwrite verdict and
    confidence with what the tool returned. The agent cannot report a verdict it never got."""
    grounded, dropped = [], []
    for m in final.get("matches", []):
        v = verdicts.get(str(m.get("nct_id", "")).upper())
        if v is None:
            dropped.append(m.get("nct_id"))
            continue
        grounded.append({**m, "nct_id": v["nct_id"], "verdict": v["verdict"], "confidence": v["confidence"]})
    order = {"eligible": 0, "excluded": 1, "not_relevant": 2}
    grounded.sort(key=lambda m: (order[m["verdict"]], -m["confidence"]))
    return {**final, "matches": grounded, "ungrounded_dropped": dropped}


async def run_agent(patient: str, *, orchestrator_model: str = "sonnet", max_checks: int = 10,
                    max_turns: int = 30, trace_dir: Path = ROOT / "runs" / "traces",
                    backend: LLMBackend | None = None, threshold: float = 0.8) -> dict[str, Any]:
    from claude_agent_sdk import AssistantMessage, ClaudeAgentOptions, ResultMessage, ToolUseBlock, query

    run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    tracer = Tracer(trace_dir / f"agent-{run_id}.jsonl")
    backend = backend or AgentSDKBackend()
    async with CTGovClient() as ctgov:
        session = MatchSession(patient, ctgov, RoutedChecker(backend, threshold=threshold, tracer=tracer),
                               tracer, max_checks=max_checks)
        opts = ClaudeAgentOptions(
            model=MODELS.get(orchestrator_model, orchestrator_model),
            system_prompt=ORCHESTRATOR_PROMPT,
            tools=[],
            mcp_servers={"trials": session.build_server()},
            allowed_tools=["mcp__trials__search_trials", "mcp__trials__get_trial",
                           "mcp__trials__check_eligibility"],
            setting_sources=[],
            strict_mcp_config=True,  # only the trials server; none of the user's own MCP servers
            env={"ENABLE_CLAUDEAI_MCP_SERVERS": "false"},
            max_turns=max_turns,
            output_format={"type": "json_schema", "schema": OUTPUT_SCHEMA},
            cli_path=getattr(backend, "cli_path", None),
        )
        tool_calls: list[str] = []
        result: Any = None
        error: str | None = None
        with tracer.span("agent_run", run_id=run_id, orchestrator=orchestrator_model) as out:
            try:
                async for msg in query(prompt=f"PATIENT DESCRIPTION:\n{patient}", options=opts):
                    if isinstance(msg, AssistantMessage):
                        tool_calls += [b.name.split("__")[-1] for b in msg.content if isinstance(b, ToolUseBlock)]
                    elif isinstance(msg, ResultMessage):
                        result = msg
            except Exception as exc:  # CLI/process failure: keep the checks already made and report the error
                error = f"{type(exc).__name__}: {exc}"[:500]
            final = (result.structured_output if result else None) or {
                "matches": [], "notes": f"no output ({error})" if error else "no output", "conditions_identified": []}
            grounded = ground_matches(final, session.verdicts)
            out.update(tool_calls=tool_calls, checks_used=session.checks_used,
                       orchestrator_cost_usd=getattr(result, "total_cost_usd", None),
                       turns=getattr(result, "num_turns", None), error=error or getattr(result, "is_error", None),
                       ctgov=ctgov.stats, dropped=grounded["ungrounded_dropped"])
        return {"run_id": run_id, "trace": str(tracer.path), "tool_calls": tool_calls,
                "checks_used": session.checks_used, **grounded}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--patient-file", type=Path)
    src.add_argument("--trec-topic", type=int, help="use a TREC 2021 synthetic patient (1-75)")
    ap.add_argument("--orchestrator", default="sonnet")
    ap.add_argument("--max-checks", type=int, default=8)
    args = ap.parse_args()
    if args.trec_topic:
        from .trec import load_topics
        patient = load_topics()[args.trec_topic]
    else:
        patient = args.patient_file.read_text(encoding="utf-8")
    out = asyncio.run(run_agent(patient, orchestrator_model=args.orchestrator, max_checks=args.max_checks))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
