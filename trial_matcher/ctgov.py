"""ClinicalTrials.gov API v2 client: search and fetch trials, with retries and a disk cache.

Every network call goes through `_get`, which retries timeouts, 429s and 5xx errors with
exponential backoff. A trial that no longer exists (404) comes back as None instead of an
exception, so one missing record never stops a batch.
"""

from __future__ import annotations

import asyncio
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

BASE_URL = "https://clinicaltrials.gov/api/v2"
DEFAULT_CACHE = Path(__file__).resolve().parent.parent / "data" / "cache" / "trials"
RETRY_STATUS = {429, 500, 502, 503, 504}


class CTGovError(RuntimeError):
    """Raised when ClinicalTrials.gov keeps failing after all retries."""


@dataclass
class Trial:
    nct_id: str
    title: str
    status: str
    conditions: list[str] = field(default_factory=list)
    summary: str = ""
    eligibility_criteria: str = ""
    minimum_age: str = ""
    maximum_age: str = ""
    sex: str = ""
    healthy_volunteers: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_prompt_text(self, max_criteria_chars: int = 12000) -> str:
        """Render the trial the way the eligibility checker sees it."""
        criteria = self.eligibility_criteria.strip()
        if len(criteria) > max_criteria_chars:
            criteria = criteria[:max_criteria_chars] + "\n[criteria truncated]"
        lines = [
            f"Trial: {self.nct_id}",
            f"Title: {self.title}",
            f"Conditions: {', '.join(self.conditions) or 'not listed'}",
            f"Sex: {self.sex or 'not listed'}",
            f"Minimum age: {self.minimum_age or 'none'}",
            f"Maximum age: {self.maximum_age or 'none'}",
            f"Accepts healthy volunteers: {self.healthy_volunteers}",
            f"Summary: {self.summary.strip()[:1500]}",
            "Eligibility criteria:",
            criteria or "(none listed)",
        ]
        return "\n".join(lines)


def parse_study(study: dict[str, Any]) -> Trial:
    """Turn one API v2 study record into a Trial. Missing fields become empty values."""
    ps = study.get("protocolSection", {})
    ident = ps.get("identificationModule", {})
    elig = ps.get("eligibilityModule", {})
    return Trial(
        nct_id=ident.get("nctId", ""),
        title=ident.get("briefTitle") or ident.get("officialTitle") or "",
        status=ps.get("statusModule", {}).get("overallStatus", ""),
        conditions=list(ps.get("conditionsModule", {}).get("conditions", []) or []),
        summary=ps.get("descriptionModule", {}).get("briefSummary", "") or "",
        eligibility_criteria=elig.get("eligibilityCriteria", "") or "",
        minimum_age=elig.get("minimumAge", "") or "",
        maximum_age=elig.get("maximumAge", "") or "",
        sex=elig.get("sex", "") or "",
        healthy_volunteers=elig.get("healthyVolunteers"),
    )


class CTGovClient:
    def __init__(
        self,
        cache_dir: Path | None = DEFAULT_CACHE,
        timeout: float = 20.0,
        max_retries: int = 4,
        base_delay: float = 1.0,
        transport: httpx.AsyncBaseTransport | None = None,
        max_concurrency: int = 4,
    ) -> None:
        self.cache_dir = cache_dir
        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_retries = max_retries
        self.base_delay = base_delay
        self._sem = asyncio.Semaphore(max_concurrency)
        self._http = httpx.AsyncClient(
            base_url=BASE_URL,
            timeout=timeout,
            transport=transport,
            follow_redirects=True,  # retired NCT ids redirect to the current record
            headers={"User-Agent": "trial-matcher-agent/0.1 (research demo)"},
        )
        self.stats = {"requests": 0, "retries": 0, "cache_hits": 0, "not_found": 0}

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> "CTGovClient":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def _get(self, path: str, params: dict[str, Any] | None = None) -> httpx.Response:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                async with self._sem:
                    self.stats["requests"] += 1
                    resp = await self._http.get(path, params=params)
                if resp.status_code in RETRY_STATUS:
                    last_error = CTGovError(f"HTTP {resp.status_code} for {path}")
                else:
                    return resp
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
            if attempt < self.max_retries:
                self.stats["retries"] += 1
                delay = self.base_delay * (2**attempt) + random.uniform(0, self.base_delay / 2)
                await asyncio.sleep(delay)
        raise CTGovError(f"giving up on {path} after {self.max_retries + 1} attempts: {last_error}")

    def _cache_path(self, nct_id: str) -> Path | None:
        return self.cache_dir / f"{nct_id}.json" if self.cache_dir else None

    async def get_trial(self, nct_id: str) -> Trial | None:
        """Fetch one trial by NCT id. Returns None if the registry has no such trial."""
        nct_id = nct_id.strip().upper()
        cache = self._cache_path(nct_id)
        if cache and cache.exists():
            self.stats["cache_hits"] += 1
            data = json.loads(cache.read_text(encoding="utf-8"))
            return None if data.get("_not_found") else Trial(**data)
        resp = await self._get(f"/studies/{nct_id}")
        if resp.status_code == 404:
            self.stats["not_found"] += 1
            if cache:
                cache.write_text(json.dumps({"_not_found": True}), encoding="utf-8")
            return None
        if resp.status_code != 200:
            raise CTGovError(f"HTTP {resp.status_code} fetching {nct_id}")
        trial = parse_study(resp.json())
        if cache:
            cache.write_text(json.dumps(trial.to_dict()), encoding="utf-8")
        return trial

    async def search_trials(
        self,
        condition: str,
        terms: str | None = None,
        recruiting_only: bool = True,
        page_size: int = 20,
    ) -> list[Trial]:
        """Search the registry by condition (and optional extra terms)."""
        params: dict[str, Any] = {"query.cond": condition, "pageSize": min(max(page_size, 1), 100)}
        if terms:
            params["query.term"] = terms
        if recruiting_only:
            params["filter.overallStatus"] = "RECRUITING"
        resp = await self._get("/studies", params=params)
        if resp.status_code != 200:
            raise CTGovError(f"HTTP {resp.status_code} searching '{condition}'")
        return [parse_study(s) for s in resp.json().get("studies", [])]
