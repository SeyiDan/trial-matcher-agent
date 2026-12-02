# Eval results

Run: 2026-12-02 12:43. Sample: 120 (patient, trial) pairs from 10 TREC 2021 topics, 4 per expert label per topic, seed 11. 0 sampled trials no longer in ClinicalTrials.gov were replaced. Checker prompt: v2.

| System | Accuracy | Macro-F1 | Eligible precision | Eligible recall | NDCG@10 | Quotes verified | Failed | Cost / patient (USD) | Latency p50 (s) |
|---|---|---|---|---|---|---|---|---|---|
| haiku | 0.750 | 0.751 | 0.769 | 0.750 | 0.934 | 99.6% | 0 | 0.0128 | 12.3 |
| sonnet | 0.767 | 0.767 | 0.775 | 0.775 | 0.964 | 100.0% | 0 | 0.1835 | 10.2 |
| router (haiku->sonnet, t=0.8) | 0.758 | 0.758 | 0.775 | 0.775 | 0.964 | 99.8% | 0 | 0.1147 | 17.4 |

Baselines (ranking only): random NDCG@10 = 0.669, BM25 keyword NDCG@10 = 0.737. Random 3-class accuracy = 0.333.

Router threshold sweep (escalate to Sonnet when Haiku confidence is below the threshold):

| Threshold | Escalated | Accuracy | Macro-F1 | Cost / patient (USD) |
|---|---|---|---|---|
| 0.5 | 5.8% | 0.742 | 0.743 | 0.0270 |
| 0.6 | 13.3% | 0.750 | 0.750 | 0.0434 |
| 0.7 | 36.7% | 0.758 | 0.758 | 0.0901 |
| 0.8 | 49.2% | 0.758 | 0.758 | 0.1147 |
| 0.85 | 55.8% | 0.767 | 0.767 | 0.1256 |
| 0.9 | 65.8% | 0.767 | 0.767 | 0.1424 |
| 0.95 | 75.0% | 0.767 | 0.767 | 0.1571 |
| 1.01 | 100.0% | 0.767 | 0.767 | 0.1964 |

Confusion matrix, haiku (rows = expert label, columns = prediction):

| expert \ predicted | eligible | excluded | not_relevant | failed |
|---|---|---|---|---|
| eligible | 30 | 8 | 2 | 0 |
| excluded | 7 | 28 | 5 | 0 |
| not_relevant | 2 | 6 | 32 | 0 |

Confusion matrix, sonnet (rows = expert label, columns = prediction):

| expert \ predicted | eligible | excluded | not_relevant | failed |
|---|---|---|---|---|
| eligible | 31 | 7 | 2 | 0 |
| excluded | 8 | 28 | 4 | 0 |
| not_relevant | 1 | 6 | 33 | 0 |

Confusion matrix, router (haiku->sonnet, t=0.8) (rows = expert label, columns = prediction):

| expert \ predicted | eligible | excluded | not_relevant | failed |
|---|---|---|---|---|
| eligible | 31 | 7 | 2 | 0 |
| excluded | 8 | 27 | 5 | 0 |
| not_relevant | 1 | 6 | 33 | 0 |

Cost is the API-equivalent cost the Claude Agent SDK reports for each call (total_cost_usd), at Anthropic list prices.
