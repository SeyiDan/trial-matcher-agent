"""Non-LLM baseline: BM25 keyword overlap between the patient description and each trial.

It can only rank, not classify, so it is compared on NDCG@10. If the LLM checker cannot
beat word overlap, the LLM is not earning its cost.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Sequence

from .ctgov import Trial

STOP = set("a an and are as at be by for from has have he her his in is it its of on or she that the "
           "this to was were with who will patient patients history".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP and len(t) > 1]


def bm25_scores(query: str, docs: Sequence[str], k1: float = 1.2, b: float = 0.75) -> list[float]:
    toks = [tokenize(d) for d in docs]
    n = len(toks)
    avgdl = sum(map(len, toks)) / n if n else 0.0
    df = Counter(t for doc in toks for t in set(doc))
    q = tokenize(query)
    scores = []
    for doc in toks:
        tf = Counter(doc)
        s = 0.0
        for t in q:
            if t not in tf:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(doc) / (avgdl or 1)))
        scores.append(s)
    return scores


def trial_text(t: Trial) -> str:
    return " ".join([t.title, " ".join(t.conditions), t.summary, t.eligibility_criteria])
