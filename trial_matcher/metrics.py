"""Scoring: classification agreement with experts, ranking quality, cost and latency."""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from typing import Any, Iterable, Sequence

from .trec import LABEL_TO_GRADE

CLASSES = ("eligible", "excluded", "not_relevant")


def classification(gold: Sequence[str], pred: Sequence[str | None]) -> dict[str, Any]:
    """Accuracy, macro-F1, per-class precision/recall and the confusion matrix.
    A failed prediction (None) counts as wrong."""
    assert len(gold) == len(pred)
    n = len(gold)
    confusion = {g: {p: 0 for p in (*CLASSES, "failed")} for g in CLASSES}
    for g, p in zip(gold, pred):
        confusion[g][p if p in CLASSES else "failed"] += 1
    per_class = {}
    for c in CLASSES:
        tp = confusion[c][c]
        fp = sum(confusion[g][c] for g in CLASSES if g != c)
        fn = sum(v for k, v in confusion[c].items() if k != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[c] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}
    correct = sum(confusion[c][c] for c in CLASSES)
    return {
        "n": n,
        "accuracy": correct / n if n else 0.0,
        "macro_f1": sum(v["f1"] for v in per_class.values()) / len(CLASSES),
        "failed": sum(confusion[g]["failed"] for g in CLASSES),
        "per_class": per_class,
        "confusion": confusion,
    }


def expected_grade(verdict: str | None, confidence: float) -> float:
    """Ranking score: expected expert grade (eligible=2, excluded=1, not relevant=0) if the
    model's confidence goes to its verdict and the rest is split evenly. Failed checks rank last."""
    if verdict not in CLASSES:
        return -1.0
    rest = (1.0 - confidence) / 2
    return sum((confidence if c == verdict else rest) * LABEL_TO_GRADE[c] for c in CLASSES)


def ndcg_at_k(ranked_gold_grades: Sequence[int], k: int = 10) -> float:
    def dcg(grades: Iterable[int]) -> float:
        return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(grades))

    ideal = dcg(sorted(ranked_gold_grades, reverse=True)[:k])
    return dcg(ranked_gold_grades[:k]) / ideal if ideal else 0.0


def mean_ndcg(rows: Sequence[dict[str, Any]], score_key: str = "score", k: int = 10) -> float:
    """rows need topic_id, label and a score; NDCG@k per topic, averaged over topics."""
    by_topic: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_topic[r["topic_id"]].append(r)
    vals = []
    for items in by_topic.values():
        ranked = sorted(items, key=lambda r: (-r[score_key], r["nct_id"]))
        vals.append(ndcg_at_k([LABEL_TO_GRADE[r["label"]] for r in ranked], k))
    return sum(vals) / len(vals) if vals else 0.0


def random_ndcg(rows: Sequence[dict[str, Any]], k: int = 10, trials: int = 2000, seed: int = 0) -> float:
    rng = random.Random(seed)
    total = 0.0
    for _ in range(trials):
        shuffled = [{**r, "score": rng.random()} for r in rows]
        total += mean_ndcg(shuffled, k=k)
    return total / trials


def summarize_numbers(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0}
    vals = sorted(values)
    p95 = vals[min(len(vals) - 1, math.ceil(0.95 * len(vals)) - 1)]
    return {"mean": statistics.fmean(vals), "p50": statistics.median(vals), "p95": p95}
