# Eval results

Run: 2026-12-02 13:09. Sample: 300 (patient, trial) pairs from 25 TREC 2021 topics, 4 per expert label per topic, seed 7. 0 sampled trials no longer in ClinicalTrials.gov were replaced. Checker prompt: v2.

| System | Accuracy | Macro-F1 | Eligible precision | Eligible recall | NDCG@10 | Quotes verified | Failed | Cost / patient (USD) | Latency p50 (s) |
|---|---|---|---|---|---|---|---|---|---|
| haiku | 0.690 | 0.692 | 0.663 | 0.690 | 0.912 | 99.2% | 0 | 0.0128 | 14.1 |
| sonnet | 0.713 | 0.715 | 0.726 | 0.690 | 0.925 | 99.9% | 0 | 0.1819 | 11.0 |
| router (haiku->sonnet, t=0.8) | 0.713 | 0.714 | 0.720 | 0.670 | 0.920 | 99.6% | 0 | 0.1031 | 18.5 |

Baselines (ranking only): random NDCG@10 = 0.667, BM25 keyword NDCG@10 = 0.629. Random 3-class accuracy = 0.333.

Router threshold sweep (escalate to Sonnet when Haiku confidence is below the threshold):

| Threshold | Escalated | Accuracy | Macro-F1 | Cost / patient (USD) |
|---|---|---|---|---|
| 0.5 | 6.3% | 0.700 | 0.702 | 0.0269 |
| 0.6 | 13.7% | 0.693 | 0.696 | 0.0412 |
| 0.7 | 31.7% | 0.707 | 0.708 | 0.0772 |
| 0.8 | 46.3% | 0.713 | 0.714 | 0.1031 |
| 0.85 | 54.7% | 0.713 | 0.715 | 0.1188 |
| 0.9 | 66.7% | 0.713 | 0.715 | 0.1399 |
| 0.95 | 80.0% | 0.713 | 0.715 | 0.1631 |
| 1.01 | 100.0% | 0.713 | 0.715 | 0.1947 |

Confusion matrix, haiku (rows = expert label, columns = prediction):

| expert \ predicted | eligible | excluded | not_relevant | failed |
|---|---|---|---|---|
| eligible | 69 | 27 | 4 | 0 |
| excluded | 23 | 64 | 13 | 0 |
| not_relevant | 12 | 14 | 74 | 0 |

Confusion matrix, sonnet (rows = expert label, columns = prediction):

| expert \ predicted | eligible | excluded | not_relevant | failed |
|---|---|---|---|---|
| eligible | 69 | 30 | 1 | 0 |
| excluded | 14 | 68 | 18 | 0 |
| not_relevant | 12 | 11 | 77 | 0 |

Confusion matrix, router (haiku->sonnet, t=0.8) (rows = expert label, columns = prediction):

| expert \ predicted | eligible | excluded | not_relevant | failed |
|---|---|---|---|---|
| eligible | 67 | 31 | 2 | 0 |
| excluded | 14 | 69 | 17 | 0 |
| not_relevant | 12 | 10 | 78 | 0 |

Cost is the API-equivalent cost the Claude Agent SDK reports for each call (total_cost_usd), at Anthropic list prices.
