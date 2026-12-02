# Eval results

Run: 2026-12-02 12:32. Sample: 120 (patient, trial) pairs from 10 TREC 2021 topics, 4 per expert label per topic, seed 11. 0 sampled trials no longer in ClinicalTrials.gov were replaced. Checker prompt: v1.

| System | Accuracy | Macro-F1 | Eligible precision | Eligible recall | NDCG@10 | Quotes verified | Failed | Cost / patient (USD) | Latency p50 (s) |
|---|---|---|---|---|---|---|---|---|---|
| haiku | 0.692 | 0.692 | 0.786 | 0.550 | 0.929 | 99.8% | 0 | 0.0123 | 12.9 |
| sonnet | 0.767 | 0.767 | 0.893 | 0.625 | 0.948 | 100.0% | 0 | 0.1721 | 11.3 |
| router (haiku->sonnet, t=0.8) | 0.758 | 0.759 | 0.893 | 0.625 | 0.948 | 100.0% | 0 | 0.0969 | 17.9 |

Baselines (ranking only): random NDCG@10 = 0.669, BM25 keyword NDCG@10 = 0.737. Random 3-class accuracy = 0.333.

Router threshold sweep (escalate to Sonnet when Haiku confidence is below the threshold):

| Threshold | Escalated | Accuracy | Macro-F1 | Cost / patient (USD) |
|---|---|---|---|---|
| 0.5 | 0.8% | 0.700 | 0.700 | 0.0134 |
| 0.6 | 6.7% | 0.717 | 0.717 | 0.0245 |
| 0.7 | 28.3% | 0.742 | 0.743 | 0.0667 |
| 0.8 | 44.2% | 0.758 | 0.759 | 0.0969 |
| 0.85 | 53.3% | 0.758 | 0.759 | 0.1116 |
| 0.9 | 61.7% | 0.758 | 0.759 | 0.1269 |
| 0.95 | 72.5% | 0.758 | 0.759 | 0.1428 |
| 1.01 | 100.0% | 0.767 | 0.767 | 0.1844 |

Confusion matrix, haiku (rows = expert label, columns = prediction):

| expert \ predicted | eligible | excluded | not_relevant | failed |
|---|---|---|---|---|
| eligible | 22 | 16 | 2 | 0 |
| excluded | 4 | 29 | 7 | 0 |
| not_relevant | 2 | 6 | 32 | 0 |

Confusion matrix, sonnet (rows = expert label, columns = prediction):

| expert \ predicted | eligible | excluded | not_relevant | failed |
|---|---|---|---|---|
| eligible | 25 | 13 | 2 | 0 |
| excluded | 2 | 34 | 4 | 0 |
| not_relevant | 1 | 6 | 33 | 0 |

Confusion matrix, router (haiku->sonnet, t=0.8) (rows = expert label, columns = prediction):

| expert \ predicted | eligible | excluded | not_relevant | failed |
|---|---|---|---|---|
| eligible | 25 | 13 | 2 | 0 |
| excluded | 2 | 33 | 5 | 0 |
| not_relevant | 1 | 6 | 33 | 0 |

Cost is the API-equivalent cost the Claude Agent SDK reports for each call (total_cost_usd), at Anthropic list prices.
