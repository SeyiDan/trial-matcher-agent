"""Eligibility checking: one patient, one trial -> eligible / excluded / not relevant.

The checker asks the model to judge the trial's criteria one by one and to quote each
criterion it relied on. Quotes are verified against the trial text, so a made-up citation
shows up in the metrics instead of passing silently.

`RoutedChecker` is the model cascade: the cheap model (Haiku) answers first, and the case
moves up to the stronger model (Sonnet) when Haiku fails or reports low confidence.
"""

from __future__ import annotations

import html
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from .ctgov import Trial
from .llm import LLMBackend, LLMResult
from .tracing import NULL_TRACER, Tracer

VERDICTS = ("eligible", "excluded", "not_relevant")

SYSTEM_PROMPT = """You screen patients for clinical trials. You get one patient description and one trial.
Decide which of three labels fits, using the definitions experts used for the TREC Clinical Trials track:

- eligible: the patient has the condition the trial studies and would be able to enroll.
- excluded: the patient has the condition the trial studies, but an exclusion criterion (or a failed
  inclusion criterion) makes them ineligible.
- not_relevant: the patient does not have the condition the trial studies, or the description gives
  no basis to consider them for it.

How to judge:
1. First decide whether the trial's target condition matches the patient. If not, answer not_relevant.
2. Then check age, sex and the inclusion and exclusion criteria against what the description states.
3. A criterion the description does not mention is "unknown". Do not exclude someone for missing
   information; screeners assume unmentioned facts are not disqualifying.
4. Quote each criterion you relied on exactly as written in the trial text (copy the words; do not
   paraphrase). List at most 6, the ones that decided the label.
5. confidence is your probability (0 to 1) that the label is right. Be honest: use lower values when the
   decision rests on interpretation or on facts the description only implies.

This is a research screening aid, not medical advice."""

# v2: one change, found by error analysis on a separate dev set of patients (runs/dev_v1).
# v1 excluded patients over temporary obstacles (an acute flare-up, a washout window, being
# a few weeks under the minimum age); the experts judged them as candidates. v2 adds rule 4.
SYSTEM_PROMPT_V2 = SYSTEM_PROMPT.replace(
    """4. Quote each criterion""",
    """4. Judge the patient as a candidate for the trial, not their exact state today. If the only
   obstacles are temporary and would resolve within about 3 months (recovering from an acute
   episode, a required washout period, reaching a minimum age soon, a pending routine step), answer
   eligible, mention the timing in the rationale, and lower your confidence. Answer excluded only for
   disqualifiers that will not resolve on that timescale: wrong disease subtype or stage, age well
   outside the range, a required prior treatment or device the patient lacks, a lasting comorbidity.
5. Quote each criterion""",
).replace("5. confidence is your probability", "6. confidence is your probability")
assert SYSTEM_PROMPT_V2 != SYSTEM_PROMPT

PROMPTS = {"v1": SYSTEM_PROMPT, "v2": SYSTEM_PROMPT_V2}

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": list(VERDICTS)},
        "confidence": {"type": "number"},
        "criteria": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "quote": {"type": "string"},
                    "kind": {"type": "string", "enum": ["inclusion", "exclusion", "age_sex", "condition"]},
                    "status": {"type": "string", "enum": ["met", "not_met", "unknown"]},
                },
                "required": ["quote", "kind", "status"],
                "additionalProperties": False,
            },
        },
        "rationale": {"type": "string"},
    },
    "required": ["verdict", "confidence", "criteria", "rationale"],
    "additionalProperties": False,
}


def build_prompt(patient: str, trial: Trial) -> str:
    return f"PATIENT DESCRIPTION:\n{patient}\n\nTRIAL:\n{trial.to_prompt_text()}\n\nGive your judgment."


_COMPARISONS = [("≥", " >= "), ("≤", " <= "), ("=>", " >= "), ("=<", " <= "), (">=", " >= "), ("<=", " <= ")]


def _norm(text: str) -> str:
    """Lowercase, unescape HTML, and drop punctuation, but keep comparison signs, so a quote that
    flips "<" and ">" no longer matches. Each sign is spelled one way ("≥" and ">=" both become ">=")."""
    text = html.unescape(text).replace("\\", "").lower()  # registry text escapes signs as "\>=" and "=\<"
    for src, dst in _COMPARISONS:
        text = text.replace(src, dst)
    text = re.sub(r"(?<![<>])([<>])(?!=)", r" \1 ", text)  # lone < or >, as its own token
    return re.sub(r"[^a-z0-9<>=]+", " ", text).strip()


def verify_quotes(criteria: list[dict[str, Any]], trial: Trial) -> tuple[int, int]:
    """Count how many quoted criteria actually appear in the trial text the model was shown
    (after normalizing case, punctuation and whitespace; comparison signs are kept). Returns (found, total)."""
    haystack = _norm(trial.to_prompt_text())
    found = total = 0
    for c in criteria:
        quote = _norm(str(c.get("quote", "")))
        if not quote:
            continue
        total += 1
        if quote in haystack:
            found += 1
    return found, total


@dataclass
class Verdict:
    verdict: str | None
    confidence: float
    criteria: list[dict[str, Any]] = field(default_factory=list)
    rationale: str = ""
    model: str = ""
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    quotes_found: int = 0
    quotes_total: int = 0
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.verdict in VERDICTS

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_result(res: LLMResult, trial: Trial) -> Verdict:
    base = dict(model=res.model, cost_usd=res.cost_usd, latency_ms=res.latency_ms,
                input_tokens=res.input_tokens, output_tokens=res.output_tokens)
    if not res.ok:
        return Verdict(verdict=None, confidence=0.0, error=res.error or "empty result", **base)
    data = res.data or {}
    verdict = data.get("verdict")
    if verdict not in VERDICTS:
        return Verdict(verdict=None, confidence=0.0, error=f"invalid verdict {verdict!r}", **base)
    try:
        conf = float(data.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = 0.0
    conf = min(max(conf, 0.0), 1.0)
    criteria = [c for c in data.get("criteria", []) if isinstance(c, dict)]
    found, total = verify_quotes(criteria, trial)
    return Verdict(verdict=verdict, confidence=conf, criteria=criteria,
                   rationale=str(data.get("rationale", ""))[:2000],
                   quotes_found=found, quotes_total=total, **base)


class Checker:
    """Single-model checker."""

    def __init__(self, backend: LLMBackend, model: str, effort: str | None = "medium", tracer: Tracer = NULL_TRACER,
                 prompt_version: str = "v1"):
        self.backend, self.model, self.effort, self.tracer = backend, model, effort, tracer
        self.prompt_version = prompt_version
        self.system_prompt = PROMPTS[prompt_version]

    async def check(self, patient: str, trial: Trial) -> Verdict:
        with self.tracer.span("check_eligibility", model=self.model, nct_id=trial.nct_id,
                              prompt=self.prompt_version) as out:
            res = await self.backend.complete(model=self.model, system=self.system_prompt,
                                              prompt=build_prompt(patient, trial), schema=SCHEMA,
                                              effort=self.effort)
            v = parse_result(res, trial)
            out.update(verdict=v.verdict, confidence=v.confidence, cost_usd=v.cost_usd,
                       input_tokens=v.input_tokens, output_tokens=v.output_tokens,
                       llm_attempts=res.attempts, llm_error=v.error,
                       quotes=f"{v.quotes_found}/{v.quotes_total}")
            return v


@dataclass
class RoutedVerdict:
    final: Verdict
    first: Verdict
    second: Verdict | None
    escalated: bool
    reason: str

    @property
    def cost_usd(self) -> float:
        return self.first.cost_usd + (self.second.cost_usd if self.second else 0.0)

    @property
    def latency_ms(self) -> float:
        return self.first.latency_ms + (self.second.latency_ms if self.second else 0.0)


def should_escalate(v: Verdict, threshold: float) -> tuple[bool, str]:
    if not v.ok:
        return True, "first_model_failed"
    if v.confidence < threshold:
        return True, f"low_confidence<{threshold}"
    return False, "confident"


def combine(first: Verdict, second: Verdict | None, threshold: float) -> RoutedVerdict:
    """Pure routing decision, shared by the live router and the offline eval."""
    esc, reason = should_escalate(first, threshold)
    if not esc:
        return RoutedVerdict(final=first, first=first, second=None, escalated=False, reason=reason)
    if second is None:
        raise ValueError("escalation needed but no second-model verdict given")
    final = second if second.ok else first
    return RoutedVerdict(final=final, first=first, second=second, escalated=True, reason=reason)


class RoutedChecker:
    def __init__(self, backend: LLMBackend, small: str = "haiku", large: str = "sonnet",
                 threshold: float = 0.8, tracer: Tracer = NULL_TRACER):
        self.small = Checker(backend, small, tracer=tracer)
        self.large = Checker(backend, large, tracer=tracer)
        self.threshold, self.tracer = threshold, tracer

    async def check(self, patient: str, trial: Trial) -> RoutedVerdict:
        with self.tracer.span("routed_check", nct_id=trial.nct_id) as out:
            first = await self.small.check(patient, trial)
            esc, _ = should_escalate(first, self.threshold)
            second = await self.large.check(patient, trial) if esc else None
            routed = combine(first, second, self.threshold)
            out.update(escalated=routed.escalated, reason=routed.reason,
                       verdict=routed.final.verdict, cost_usd=routed.cost_usd)
            return routed
