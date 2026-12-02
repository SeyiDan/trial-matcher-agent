# Clinical Trial Copilot

An AI agent that reads a patient description, searches ClinicalTrials.gov, checks each candidate trial's eligibility criteria one by one, and returns ranked matches with the exact criteria it relied on. It is scored against **expert judgments from the TREC 2021 Clinical Trials track**, not labels I wrote.

> Research demo, not medical advice. It is tested only on the synthetic patient descriptions in the TREC benchmark; no real patient data is used anywhere.

## Why this problem

Before a treatment is approved it is tested in clinical trials, and every trial has a list of inclusion and exclusion criteria. Matching one patient means reading pages of criteria per trial, by hand. Recruitment is a widely reported bottleneck for trials, and NIH researchers have shown LLMs can help ([TrialGPT, Nature Communications 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11574183)). This project builds that kind of system end to end and measures it the same way.

## Results

300 (patient, trial) pairs from 25 TREC patients, balanced across the three expert labels (full report: [`runs/full/results.md`](runs/full/results.md)).

| System | Agrees with experts (3-class accuracy) | Macro-F1 | NDCG@10 | Quotes verified | Cost per patient* |
|---|---|---|---|---|---|
| Random guess | 33.3% | - | 0.667 | - | - |
| BM25 keyword ranking | - | - | 0.629 | - | - |
| Claude Haiku 5.5 | 69.0% | 0.692 | 0.912 | 99.6% | $0.0125 |
| Claude Sonnet 5.5 | 72.3% | 0.724 | 0.927 | 100.0% | $0.1705 |
| **Router: Haiku, escalate to Sonnet below 0.8 confidence** | **71.7%** | **0.717** | **0.918** | 99.8% | **$0.0955** |

\*API-equivalent cost of the 12 eligibility checks per patient, as reported by the Claude Agent SDK.

What the numbers say:
- **Both models agree with the experts on 69–72% of pairs, against 33% for guessing.** With 300 pairs, each accuracy has a margin of about ±5 points (95%), so Haiku and Sonnet are not clearly separated. A paired test on the same 300 pairs agrees: Sonnet alone was right on 19 pairs, Haiku alone on 9 (exact McNemar test, p = 0.09).
- **Haiku costs 13.6× less than Sonnet** for 3.3 points lower accuracy.
- **The router escalated 46% of pairs and closed most of that gap** (71.7% vs 72.3%) at 56% of Sonnet's cost. The sweep in the full report shows the trade-off at other thresholds.
- **Ranking beats both baselines clearly** (0.91–0.93 NDCG@10 vs 0.667 random). Keyword overlap scores *below* random here, because the trials experts judged for each patient were all retrieved for being topically similar; telling them apart takes reading the criteria.
- **Quotes are checked, not invented.** 99.6–100% of the criteria the models cited appear in the trial text the model was shown. The match ignores case and punctuation but keeps comparison signs, so a quote that turns "≥" into "≤" fails. Haiku's 6 misses were joined fields, light paraphrases, patient facts mixed into a quote, and one garbled comparison sign. Two limits: a match shows the quote exists, not that the criterion was applied correctly, and 17% of Haiku's quotes and 13% of Sonnet's are 3 words or fewer (often a field such as "Sex: ALL"), which are easy to match.
- **Main error: the models are stricter than the experts.** About a third of expert-*eligible* pairs were labeled *excluded* (29 of 100 for Haiku, 32 for Sonnet). This is the next thing to work on.
- **Reliability:** 0 failed calls out of 600 in this run.

### Improvement round: a prompt fix that did not generalize

I tried to fix the "too strict" errors without touching the test set:

1. **Separate dev set.** 120 pairs from 10 *other* TREC patients (`--exclude-topics-from runs/full/sample.json`).
2. **Error analysis** (`scripts/error_analysis.py`). Of Sonnet's 13 eligible→excluded errors on dev, 6 were temporary obstacles: an asthma flare-up right now, a 5-month-old for a trial starting at 6 months, a vitamin D washout window. The model judged the patient's state today; the experts judged them as candidates. The other 7 were hard criteria the current trial text really does rule out (for example age 55 against a minimum of 65), likely outdated or lenient labels, so I left those alone.
3. **One change (prompt v2):** temporary obstacles that resolve within about 3 months no longer mean *excluded*.
4. **Dev looked good:** Haiku accuracy 69.2% → 75.0%, Sonnet unchanged at 76.7%, and recall for *eligible* up on both.
5. **One run on the held-out test set:**

| Test set, 300 pairs | Accuracy v1 → v2 | Eligible precision v1 → v2 | Eligible recall v1 → v2 |
|---|---|---|---|
| Haiku 5.5 | 69.0% → 69.0% | 75.0% → 66.3% | 66.0% → 69.0% |
| Sonnet 5.5 | 72.3% → 71.3% | 77.6% → 72.6% | 66.0% → 69.0% |
| Router (t=0.8) | 71.7% → 71.3% | 78.0% → 72.0% | 64.0% → 67.0% |

**Result: no gain on the test set.** v2 finds a few more truly eligible patients, but it also calls more excluded patients eligible, and overall agreement does not improve. The dev gain came from a 10-patient sample and did not transfer. **v1 stays the default.** v2 is kept in `checker.PROMPTS` with both runs (`runs/dev_v1`, `runs/dev_v2`, `runs/full_v2`) so the result can be reproduced. Next idea, not yet tried: a larger dev set, and judging temporary obstacles per criterion instead of with a blanket rule.

## How it works

```
patient description
      │
      ▼
 Orchestrator agent (Claude Sonnet 5.5, Claude Agent SDK)
      │  decides what to search, which trials to check, when to stop
      │
      ├── search_trials ───────► ClinicalTrials.gov API v2 (retries, cache)
      ├── get_trial ───────────► ClinicalTrials.gov API v2
      └── check_eligibility ───► Routed checker
                                   1. Claude Haiku 5.5 judges the trial
                                   2. confidence < 0.8 or failure → Claude Sonnet 5.5
                                   3. every quoted criterion verified against the trial text
      │
      ▼
 ranked matches, grounded: any verdict the tools did not return is dropped
```

**Agentic, but with guard rails in code, not just in the prompt:**
- **Tools over MCP.** The agent can only act through three MCP tools. The same registry tools are also exposed as a standalone MCP server (`python -m trial_matcher.mcp_server`) usable from Claude Code or Claude Desktop.
- **Budget.** `check_eligibility` enforces a per-run cap; once spent, the tool tells the agent to finish with what it has.
- **Failure handling.** Registry calls retry timeouts, 429s and 5xx with exponential backoff; retired trial IDs follow redirects; a missing trial returns "not found" instead of crashing. Model calls retry transient errors; a failed Haiku call escalates to Sonnet.
- **Grounding.** The final answer is cross-checked against what the tools actually returned. Matches the agent never checked are dropped, and verdicts and confidences are overwritten with the tool's values.
- **Citations you can check.** The checker must quote the criteria it used. Each quote is matched against the text the model was shown, and the verified rate is reported as a metric.
- **Isolation.** Model calls load no user settings, hooks or MCP servers (`setting_sources=[]`, `strict_mcp_config=True`), so results do not depend on whose machine runs them.

**Observability.** Every run writes a JSONL trace: one span per agent run, tool call and model call, with nesting, duration, tokens, cost, retries and errors. Example from one agent run on TREC patient 8 (`runs/demo/`): 2 searches, 6 eligibility checks, 2 further checks refused by the budget, 5 of 6 checks escalated to Sonnet, 134 s end to end.

## Evaluation method

- **Data.** TREC 2021 Clinical Trials: 75 expert-written synthetic patients and 35,832 expert judgments, each labeling a (patient, trial) pair as *eligible*, *excluded* (has the condition but fails a criterion) or *not relevant*.
- **Sample.** A seeded, balanced sample: topics with at least 4 trials of each label, 4 per label per topic. Trials no longer in the registry are replaced automatically.
- **Metrics.** 3-class accuracy and macro-F1; precision and recall for *eligible*; NDCG@10 for ranking; share of quoted criteria found verbatim in the trial; cost per patient and latency.
- **Router.** Computed from the Haiku and Sonnet runs with the same routing function the live agent uses (`checker.combine`). The 0.8 threshold was fixed before the eval; the sweep is shown to explain the trade-off, not to pick the best-looking number.
- **Cost.** The API-equivalent cost the Claude Agent SDK reports per call, at Anthropic list prices.

**Limits, stated plainly.**
- Trial text is fetched from ClinicalTrials.gov today; experts judged versions from 2021, so some criteria have changed since.
- Ranking is measured by re-ranking each patient's sampled pool of 12 judged trials, not by retrieval over the whole registry, so NDCG here is not comparable to TREC leaderboard numbers. A random ordering already scores fairly high on a pool this size; compare against the random and BM25 rows.
- Sample sizes are modest (see Results), so small differences between systems are within noise.

## Run it

Requires Python 3.11+ and either the Claude Code CLI signed in (`claude auth login`) or `ANTHROPIC_API_KEY`.

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows; use bin/activate elsewhere
pip install -e ".[dev]"
python -m trial_matcher.trec                         # download TREC 2021 topics + expert labels (~0.7 MB)
pytest -q                                            # unit tests: no network, no model calls

python -m trial_matcher.agent --trec-topic 8         # run the agent on a TREC patient
python -m trial_matcher.evaluate --topics 5 --out runs/smoke     # small eval
python -m trial_matcher.evaluate --topics 25 --out runs/full     # the eval in Results
```

An eval interrupted midway (for example by a usage limit) resumes where it stopped when re-run with the same `--out`.

## Layout

| Path | What it is |
|---|---|
| `trial_matcher/agent.py` | Orchestrator agent, MCP tools, budget and grounding |
| `trial_matcher/checker.py` | Eligibility prompt, output schema, quote verification, Haiku→Sonnet router |
| `trial_matcher/ctgov.py` | ClinicalTrials.gov client with retries, redirects and cache |
| `trial_matcher/mcp_server.py` | Standalone MCP server for the registry tools |
| `trial_matcher/evaluate.py` | Eval harness, router simulation, baselines, report |
| `trial_matcher/metrics.py`, `baselines.py` | Scoring and the BM25 baseline |
| `trial_matcher/tracing.py` | JSONL tracing |
| `scripts/error_analysis.py` | Lists one kind of error with the criteria the model cited |
| `runs/full/` | Results, per-pair predictions, sample used (prompt v1, the default) |
| `runs/dev_v1/`, `runs/dev_v2/`, `runs/full_v2/` | Improvement round: dev runs and the v2 test run |
| `tests/` | Unit tests (mocked registry and model) |

Built with Claude Code.
