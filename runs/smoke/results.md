# Eval results

Run: 2026-12-02 11:28. Sample: 60 (patient, trial) pairs from 5 TREC 2021 topics, 4 per expert label per topic, seed 7. 0 sampled trials no longer in ClinicalTrials.gov were replaced.

| System | Accuracy | Macro-F1 | Eligible precision | Eligible recall | NDCG@10 | Quotes verified | Failed | Cost / patient (USD) | Latency p50 (s) |
|---|---|---|---|---|---|---|---|---|---|
| haiku | 0.717 | 0.718 | 0.750 | 0.750 | 0.961 | 83.1% | 0 | 0.0127 | 9.5 |
| sonnet | 0.800 | 0.801 | 0.842 | 0.800 | 0.973 | 93.9% | 0 | 0.1691 | 7.3 |
| router (haiku->sonnet, t=0.8) | 0.767 | 0.769 | 0.833 | 0.750 | 0.963 | 85.8% | 0 | 0.0933 | 11.3 |

Baselines (ranking only): random NDCG@10 = 0.670, BM25 keyword NDCG@10 = 0.634. Random 3-class accuracy = 0.333.

Router threshold sweep (escalate to Sonnet when Haiku confidence is below the threshold):

| Threshold | Escalated | Accuracy | Macro-F1 | Cost / patient (USD) |
|---|---|---|---|---|
| 0.5 | 8.3% | 0.717 | 0.717 | 0.0295 |
| 0.6 | 16.7% | 0.733 | 0.736 | 0.0458 |
| 0.7 | 31.7% | 0.767 | 0.769 | 0.0724 |
| 0.8 | 43.3% | 0.767 | 0.769 | 0.0933 |
| 0.85 | 53.3% | 0.800 | 0.801 | 0.1142 |
| 0.9 | 70.0% | 0.800 | 0.801 | 0.1397 |
| 0.95 | 76.7% | 0.800 | 0.801 | 0.1488 |
| 1.01 | 100.0% | 0.800 | 0.801 | 0.1818 |

Confusion matrix, haiku (rows = expert label, columns = prediction):

| expert \ predicted | eligible | excluded | not_relevant | failed |
|---|---|---|---|---|
| eligible | 15 | 5 | 0 | 0 |
| excluded | 3 | 13 | 4 | 0 |
| not_relevant | 2 | 3 | 15 | 0 |

Confusion matrix, sonnet (rows = expert label, columns = prediction):

| expert \ predicted | eligible | excluded | not_relevant | failed |
|---|---|---|---|---|
| eligible | 16 | 3 | 1 | 0 |
| excluded | 2 | 16 | 2 | 0 |
| not_relevant | 1 | 3 | 16 | 0 |

Confusion matrix, router (haiku->sonnet, t=0.8) (rows = expert label, columns = prediction):

| expert \ predicted | eligible | excluded | not_relevant | failed |
|---|---|---|---|---|
| eligible | 15 | 4 | 1 | 0 |
| excluded | 2 | 16 | 2 | 0 |
| not_relevant | 1 | 4 | 15 | 0 |

Cost is the API-equivalent cost the Claude Agent SDK reports for each call (total_cost_usd), at Anthropic list prices.
