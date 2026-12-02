"""Load the TREC Clinical Trials 2021 benchmark and draw a reproducible eval sample.

Topics are 75 synthetic patient descriptions written by medical experts. Qrels are expert
judgments for (topic, trial) pairs: 0 = not relevant, 1 = excluded, 2 = eligible.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "trec"
LABELS = {0: "not_relevant", 1: "excluded", 2: "eligible"}
LABEL_TO_GRADE = {v: k for k, v in LABELS.items()}


@dataclass(frozen=True)
class Pair:
    topic_id: int
    nct_id: str
    label: str  # expert label: eligible / excluded / not_relevant


def load_topics(path: Path = DATA_DIR / "topics2021.xml") -> dict[int, str]:
    text = path.read_text(encoding="utf-8")
    topics = {}
    for num, body in re.findall(r'<topic number="(\d+)">(.*?)</topic>', text, flags=re.S):
        topics[int(num)] = " ".join(body.split())
    return topics


def load_qrels(path: Path = DATA_DIR / "qrels2021.txt") -> dict[int, dict[str, str]]:
    """topic id -> {nct id -> label}."""
    qrels: dict[int, dict[str, str]] = defaultdict(dict)
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 4:
            continue
        topic, _, nct, grade = parts
        qrels[int(topic)][nct] = LABELS[int(grade)]
    return dict(qrels)


def sample_pairs(
    qrels: dict[int, dict[str, str]],
    n_topics: int,
    per_label: int,
    seed: int = 7,
    exclude_ncts: set[str] | None = None,
    exclude_topics: set[int] | None = None,
) -> list[Pair]:
    """Pick `n_topics` topics that have at least `per_label` trials of every label, then
    `per_label` trials of each label per topic. Same seed -> same sample, every time.

    `exclude_ncts` lets the caller drop trials that no longer exist in the registry.
    `exclude_topics` keeps a dev sample disjoint from the test sample.
    """
    rng = random.Random(seed)
    exclude = exclude_ncts or set()
    eligible_topics = []
    for topic in sorted(qrels):
        if exclude_topics and topic in exclude_topics:
            continue
        by_label = defaultdict(list)
        for nct, label in sorted(qrels[topic].items()):
            if nct not in exclude:
                by_label[label].append(nct)
        if all(len(by_label[lab]) >= per_label for lab in LABELS.values()):
            eligible_topics.append((topic, by_label))
    if len(eligible_topics) < n_topics:
        raise ValueError(f"only {len(eligible_topics)} topics have {per_label} trials of each label")
    chosen = rng.sample(eligible_topics, n_topics)
    pairs = []
    for topic, by_label in sorted(chosen):
        for label in LABELS.values():
            for nct in rng.sample(by_label[label], per_label):
                pairs.append(Pair(topic, nct, label))
    return pairs


SOURCES = {
    "topics2021.xml": "https://www.trec-cds.org/topics2021.xml",
    "qrels2021.txt": "https://trec.nist.gov/data/trials/qrels2021.txt",
}


def download(dest: Path = DATA_DIR) -> None:
    """Fetch the benchmark files from their official hosts (they are not redistributed here)."""
    import httpx

    dest.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        resp = httpx.get(url, timeout=60, follow_redirects=True)
        resp.raise_for_status()
        (dest / name).write_bytes(resp.content)
        print(f"saved {name} ({len(resp.content):,} bytes)")


if __name__ == "__main__":
    download()
