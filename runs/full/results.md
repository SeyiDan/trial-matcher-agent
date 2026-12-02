# Eval results

Run: 2026-12-02 17:56. Sample: 300 (patient, trial) pairs from 25 TREC 2021 topics, 4 per expert label per topic, seed 7. 0 sampled trials no longer in ClinicalTrials.gov were replaced. Checker prompt: v1.

| System | Accuracy | Macro-F1 | Eligible precision | Eligible recall | NDCG@10 | Quotes verified | Failed | Cost / patient (USD) | Latency p50 (s) |
|---|---|---|---|---|---|---|---|---|---|
| haiku | 0.690 | 0.692 | 0.750 | 0.660 | 0.912 | 99.6% | 0 | 0.0125 | 8.6 |
| sonnet | 0.723 | 0.724 | 0.776 | 0.660 | 0.927 | 100.0% | 0 | 0.1705 | 7.0 |
| router (haiku->sonnet, t=0.8) | 0.717 | 0.717 | 0.780 | 0.640 | 0.918 | 99.8% | 0 | 0.0955 | 9.8 |

Baselines (ranking only): random NDCG@10 = 0.667, BM25 keyword NDCG@10 = 0.629. Random 3-class accuracy = 0.333.

Router threshold sweep (escalate to Sonnet when Haiku confidence is below the threshold):

| Threshold | Escalated | Accuracy | Macro-F1 | Cost / patient (USD) |
|---|---|---|---|---|
| 0.5 | 3.3% | 0.687 | 0.689 | 0.0197 |
| 0.6 | 12.3% | 0.693 | 0.695 | 0.0357 |
| 0.7 | 32.0% | 0.710 | 0.711 | 0.0724 |
| 0.8 | 46.0% | 0.717 | 0.717 | 0.0955 |
| 0.85 | 52.7% | 0.717 | 0.717 | 0.1075 |
| 0.9 | 63.0% | 0.720 | 0.721 | 0.1241 |
| 0.95 | 77.7% | 0.723 | 0.724 | 0.1482 |
| 1.01 | 100.0% | 0.723 | 0.724 | 0.1829 |

Confusion matrix, haiku (rows = expert label, columns = prediction):

| expert \ predicted | eligible | excluded | not_relevant | failed |
|---|---|---|---|---|
| eligible | 66 | 29 | 5 | 0 |
| excluded | 13 | 68 | 19 | 0 |
| not_relevant | 9 | 18 | 73 | 0 |

Confusion matrix, sonnet (rows = expert label, columns = prediction):

| expert \ predicted | eligible | excluded | not_relevant | failed |
|---|---|---|---|---|
| eligible | 66 | 32 | 2 | 0 |
| excluded | 9 | 72 | 19 | 0 |
| not_relevant | 10 | 11 | 79 | 0 |

Confusion matrix, router (haiku->sonnet, t=0.8) (rows = expert label, columns = prediction):

| expert \ predicted | eligible | excluded | not_relevant | failed |
|---|---|---|---|---|
| eligible | 64 | 32 | 4 | 0 |
| excluded | 9 | 72 | 19 | 0 |
| not_relevant | 9 | 12 | 79 | 0 |

Cost is the API-equivalent cost the Claude Agent SDK reports for each call (total_cost_usd), at Anthropic list prices.
