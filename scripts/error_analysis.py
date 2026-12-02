"""Print the checker's errors of one kind from an eval run, with the criteria it said were
not met and its rationale, so the failure pattern can be read and categorized.

    python scripts/error_analysis.py runs/dev_v1 --model sonnet --expert eligible --predicted excluded
"""

import argparse
import json
from pathlib import Path

from trial_matcher.trec import load_topics

ap = argparse.ArgumentParser()
ap.add_argument("run", type=Path)
ap.add_argument("--model", default="sonnet")
ap.add_argument("--expert", default="eligible")
ap.add_argument("--predicted", default="excluded")
ap.add_argument("--limit", type=int, default=50)
args = ap.parse_args()

topics = load_topics()
shown = 0
for line in (args.run / f"pred_{args.model}.jsonl").read_text(encoding="utf-8").splitlines():
    rec = json.loads(line)
    v = rec["verdict"]
    if rec["label"] != args.expert or v["verdict"] != args.predicted:
        continue
    topic, nct = rec["key"].split("|")
    print(f"=== topic {topic} / {nct}  conf={v['confidence']:.2f}")
    print("patient:", topics[int(topic)][:300])
    for c in v["criteria"]:
        if c["status"] != "met":
            print(f"  [{c['kind']}/{c['status']}] {c['quote'][:200]}")
    print("  why:", v["rationale"][:500])
    shown += 1
    if shown >= args.limit:
        break
print(f"\n{shown} cases")
