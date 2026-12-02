"""Standalone MCP server (stdio) exposing the ClinicalTrials.gov tools to any MCP client,
such as Claude Code or Claude Desktop.

    claude mcp add trials -- python -m trial_matcher.mcp_server

Only the read-only registry tools are exposed here. Eligibility checking stays inside the
agent, where its budget and tracing apply.
"""

from __future__ import annotations

from mcp.server import MCPServer

from .ctgov import CTGovClient, CTGovError

server = MCPServer(name="clinical-trials", instructions="Search and read ClinicalTrials.gov records.")
_client: CTGovClient | None = None


def _ctgov() -> CTGovClient:
    global _client
    if _client is None:
        _client = CTGovClient()
    return _client


@server.tool(description="Search ClinicalTrials.gov for recruiting trials by condition.")
async def search_trials(condition: str, extra_terms: str | None = None, max_results: int = 15) -> list[dict]:
    try:
        trials = await _ctgov().search_trials(condition, extra_terms, page_size=max_results)
    except CTGovError as exc:
        raise RuntimeError(f"search failed: {exc}") from exc
    return [{"nct_id": t.nct_id, "title": t.title, "status": t.status, "conditions": t.conditions[:5]}
            for t in trials]


@server.tool(description="Get one trial's details, including full eligibility criteria.")
async def get_trial(nct_id: str) -> dict:
    trial = await _ctgov().get_trial(nct_id)
    if trial is None:
        raise ValueError(f"{nct_id} not found")
    return trial.to_dict()


if __name__ == "__main__":
    server.run("stdio")
