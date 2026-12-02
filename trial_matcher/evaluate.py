"""Eval harness: score the eligibility checker against TREC 2021 expert judgments.

    python -m trial_matcher.evaluate --topics 5 --per-label 4 --out runs/smoke
    python -m trial_matcher.evaluate --topics 25 --per-label 4 --out runs/full

What it does:
1. Draws a seeded sample of (patient, trial) pairs, balanced across the three expert labels,
   dropping trials that no longer exist in the registry.
2. Runs each model (default: haiku, sonnet) on every pair, writing predictions as it goes.
   Re-running with the same --out resumes instead of starting over.
3. Scores each model, the Haiku->Sonnet router (computed from the two runs with the same
   routing rule the live agent uses), a threshold sweep, and baselines (random, BM25).
4. Writes results.json and results.md to --out, plus a JSONL trace of every model call.

Ranking is measured by re-ranking each topic's sampled pool of judged trials, not by
retrieval over the full registry; the README says so next to the numbers.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from .baselines import bm25_scores, trial_text
from .checker import Checker, Verdict, combine, verify_quotes
from .ctgov import CTGovClient, Trial
from .llm import AgentSDKBackend, LLMBackend
from .metrics import classification, expected_grade, mean_ndcg, random_ndcg, summarize_numbers
from .tracing import Tracer
from .trec import Pair, load_qrels, load_topics, sample_pairs

ROOT = Path(__file__).resolve().parent.parent


async def fetch_sample(ctgov: CTGovClient, qrels, n_topics: int, per_label: int, seed: int,
                       exclude_topics: set[int] | None = None):
    """Sample, fetch, and resample around trials missing from the registry until stable."""
    missing: set[str] = set()
    for _ in range(10):
        pairs = sample_pairs(qrels, n_topics, per_label, seed=seed, exclude_ncts=missing,
                             exclude_topics=exclude_topics)
        trials = await asyncio.gather(*(ctgov.get_trial(p.nct_id) for p in pairs))
        newly_missing = {p.nct_id for p, t in zip(pairs, trials) if t is None}
        if not newly_missing:
            return pairs, {p.nct_id: t for p, t in zip(pairs, trials)}, missing
        missing |= newly_missing
    raise RuntimeError("sample kept hitting missing trials")


def _key(p: Pair) -> str:
    return f"{p.topic_id}|{p.nct_id}"


async def run_model(model: str, pairs: list[Pair], topics: dict[int, str], trials: dict[str, Trial],
                    backend: LLMBackend, out_dir: Path, concurrency: int, tracer: Tracer,
                    effort: str | None, prompt_version: str = "v1") -> dict[str, Verdict]:
    pred_path = out_dir / f"pred_{model}.jsonl"
    done: dict[str, Verdict] = {}
    wanted = {_key(p) for p in pairs}
    if pred_path.exists():
        for line in pred_path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec["key"] not in wanted:  # from a different sample; ignore rather than crash
                continue
            if rec["verdict"].get("error") is None:  # failed calls get retried on resume
                v = Verdict(**rec["verdict"])
                # re-verify quotes so a change to the verifier applies to cached predictions too
                v.quotes_found, v.quotes_total = verify_quotes(v.criteria, trials[rec["key"].split("|")[1]])
                done[rec["key"]] = v
    todo = [p for p in pairs if _key(p) not in done]
    print(f"[{model}] {len(done)} cached, {len(todo)} to run", flush=True)
    checker = Checker(backend, model, effort=effort, tracer=tracer, prompt_version=prompt_version)
    sem = asyncio.Semaphore(concurrency)
    auth_failures = 0
    progress = {"n": 0}

    async def one(p: Pair) -> None:
        nonlocal auth_failures
        if auth_failures >= 3:
            return
        async with sem:
            if auth_failures >= 3:
                return
            v = await checker.check(topics[p.topic_id], trials[p.nct_id])
        if v.error and ("authenticat" in v.error.lower() or "login" in v.error.lower()):
            auth_failures += 1
        done[_key(p)] = v
        with pred_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"key": _key(p), "label": p.label, "verdict": v.to_dict()}) + "\n")
        progress["n"] += 1
        if progress["n"] % 10 == 0:
            print(f"[{model}] {progress['n']}/{len(todo)}", flush=True)

    await asyncio.gather(*(one(p) for p in todo))
    if auth_failures >= 3:
        raise SystemExit("Stopped: Claude login failed. Run `claude auth login` (or set ANTHROPIC_API_KEY) and re-run; finished pairs are kept.")
    return done


def score(pairs: list[Pair], verdicts: dict[str, Verdict], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    gold = [p.label for p in pairs]
    preds = [verdicts[_key(p)] for p in pairs]
    cls = classification(gold, [v.verdict for v in preds])
    rows = [{"topic_id": p.topic_id, "nct_id": p.nct_id, "label": p.label,
             "score": expected_grade(v.verdict, v.confidence)} for p, v in zip(pairs, preds)]
    found = sum(v.quotes_found for v in preds)
    total = sum(v.quotes_total for v in preds)
    n_topics = len({p.topic_id for p in pairs})
    cost = sum(v.cost_usd for v in preds)
    return {
        **cls,
        "ndcg@10": mean_ndcg(rows),
        "quote_verified_rate": found / total if total else None,
        "quotes_total": total,
        "cost_usd_total": cost,
        "cost_usd_per_patient": cost / n_topics if n_topics else 0.0,
        "latency_ms": summarize_numbers([v.latency_ms for v in preds if v.ok]),
        "tokens_in": sum(v.input_tokens for v in preds),
        "tokens_out": sum(v.output_tokens for v in preds),
        **(extra or {}),
    }


def router_verdicts(pairs, small: dict[str, Verdict], large: dict[str, Verdict], threshold: float):
    """Apply the live router's rule (checker.combine) to the two recorded runs. Cost and
    latency add the large model only for escalated pairs, exactly as the live router would."""
    out, escalated = {}, 0
    for p in pairs:
        k = _key(p)
        routed = combine(small[k], large[k], threshold)
        v = Verdict(**routed.final.to_dict())
        v.cost_usd, v.latency_ms = routed.cost_usd, routed.latency_ms
        v.input_tokens = routed.first.input_tokens + (routed.second.input_tokens if routed.second else 0)
        v.output_tokens = routed.first.output_tokens + (routed.second.output_tokens if routed.second else 0)
        out[k] = v
        escalated += routed.escalated
    return out, escalated / len(pairs)


def render_markdown(res: dict[str, Any]) -> str:
    s = res["sample"]
    lines = [
        "# Eval results",
        "",
        f"Run: {res['run_at']}. Sample: {s['pairs']} (patient, trial) pairs from {s['topics']} TREC 2021 "
        f"topics, {s['per_label']} per expert label per topic, seed {s['seed']}. "
        f"{s['missing_trials_replaced']} sampled trials no longer in ClinicalTrials.gov were replaced. "
        f"Checker prompt: {res['settings'].get('prompt', 'v1')}.",
        "",
        "| System | Accuracy | Macro-F1 | Eligible precision | Eligible recall | NDCG@10 | Quotes verified | Failed | Cost / patient (USD) | Latency p50 (s) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, m in res["systems"].items():
        pc = m["per_class"]["eligible"]
        q = f"{m['quote_verified_rate']:.1%}" if m["quote_verified_rate"] is not None else "-"
        lines.append(
            f"| {name} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} | {pc['precision']:.3f} | {pc['recall']:.3f} | "
            f"{m['ndcg@10']:.3f} | {q} | {m['failed']} | {m['cost_usd_per_patient']:.4f} | {m['latency_ms']['p50']/1000:.1f} |")
    b = res["baselines"]
    lines += ["", f"Baselines (ranking only): random NDCG@10 = {b['random_ndcg@10']:.3f}, "
                  f"BM25 keyword NDCG@10 = {b['bm25_ndcg@10']:.3f}. Random 3-class accuracy = 0.333.", ""]
    if res.get("threshold_sweep"):
        lines += ["Router threshold sweep (escalate to Sonnet when Haiku confidence is below the threshold):", "",
                  "| Threshold | Escalated | Accuracy | Macro-F1 | Cost / patient (USD) |", "|---|---|---|---|---|"]
        for row in res["threshold_sweep"]:
            lines.append(f"| {row['threshold']} | {row['escalation_rate']:.1%} | {row['accuracy']:.3f} | "
                         f"{row['macro_f1']:.3f} | {row['cost_usd_per_patient']:.4f} |")
    for name, m in res["systems"].items():
        lines += ["", f"Confusion matrix, {name} (rows = expert label, columns = prediction):", "",
                  "| expert \\ predicted | eligible | excluded | not_relevant | failed |", "|---|---|---|---|---|"]
        for g, row in m["confusion"].items():
            lines.append(f"| {g} | {row['eligible']} | {row['excluded']} | {row['not_relevant']} | {row['failed']} |")
    lines += ["", "Cost is the API-equivalent cost the Claude Agent SDK reports for each call "
                  "(total_cost_usd), at Anthropic list prices."]
    return "\n".join(lines) + "\n"


async def main_async(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    # Cached predictions are reused on resume, so a folder must hold one configuration only.
    settings = {"topics": args.topics, "per_label": args.per_label, "seed": args.seed, "effort": args.effort,
                "prompt": args.prompt, "exclude_topics_from": str(args.exclude_topics_from or "")}
    settings_path = out_dir / "run_settings.json"
    if settings_path.exists():
        previous = json.loads(settings_path.read_text(encoding="utf-8"))
        changed = {k: (previous.get(k), v) for k, v in settings.items() if previous.get(k) != v}
        if changed:
            raise SystemExit(f"{out_dir} was created with different settings {changed}; "
                             "use a new --out so old predictions are not reused.")
    else:
        settings_path.write_text(json.dumps(settings, indent=1), encoding="utf-8")
    topics, qrels = load_topics(), load_qrels()
    tracer = Tracer(out_dir / "trace.jsonl")
    backend = AgentSDKBackend()
    async with CTGovClient() as ctgov:
        with tracer.span("fetch_sample"):
            exclude = set()
            if args.exclude_topics_from:
                exclude = {p["topic_id"] for p in json.loads(args.exclude_topics_from.read_text(encoding="utf-8"))}
            pairs, trials, missing = await fetch_sample(ctgov, qrels, args.topics, args.per_label, args.seed,
                                                        exclude_topics=exclude)
    (out_dir / "sample.json").write_text(json.dumps([p.__dict__ for p in pairs], indent=1), encoding="utf-8")
    print(f"sample: {len(pairs)} pairs, {len(missing)} missing trials replaced", flush=True)

    runs: dict[str, dict[str, Verdict]] = {}
    for model in args.models:
        with tracer.span("eval_model", model=model):
            runs[model] = await run_model(model, pairs, topics, trials, backend, out_dir,
                                          args.concurrency, tracer, args.effort, args.prompt)

    systems = {m: score(pairs, runs[m]) for m in args.models}
    sweep = []
    if {"haiku", "sonnet"} <= set(runs):
        rv, rate = router_verdicts(pairs, runs["haiku"], runs["sonnet"], args.threshold)
        systems[f"router (haiku->sonnet, t={args.threshold})"] = score(pairs, rv, {"escalation_rate": rate})
        for t in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.01):
            rv_t, rate_t = router_verdicts(pairs, runs["haiku"], runs["sonnet"], t)
            m = score(pairs, rv_t)
            sweep.append({"threshold": t, "escalation_rate": rate_t, "accuracy": m["accuracy"],
                          "macro_f1": m["macro_f1"], "cost_usd_per_patient": m["cost_usd_per_patient"]})

    rows = [{"topic_id": p.topic_id, "nct_id": p.nct_id, "label": p.label} for p in pairs]
    by_topic: dict[int, list[int]] = {}
    for i, p in enumerate(pairs):
        by_topic.setdefault(p.topic_id, []).append(i)
    for tid, idxs in by_topic.items():
        scores = bm25_scores(topics[tid], [trial_text(trials[pairs[i].nct_id]) for i in idxs])
        for i, s in zip(idxs, scores):
            rows[i]["score"] = s
    result = {
        "run_at": time.strftime("%Y-%m-%d %H:%M"),
        "sample": {"pairs": len(pairs), "topics": len(by_topic), "per_label": args.per_label,
                   "seed": args.seed, "missing_trials_replaced": len(missing)},
        "settings": {"models": args.models, "effort": args.effort, "threshold": args.threshold,
                     "prompt": args.prompt},
        "systems": systems,
        "threshold_sweep": sweep,
        "baselines": {"random_ndcg@10": random_ndcg(rows), "bm25_ndcg@10": mean_ndcg(rows)},
    }
    (out_dir / "results.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (out_dir / "results.md").write_text(render_markdown(result), encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topics", type=int, default=5)
    ap.add_argument("--per-label", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--models", default="haiku,sonnet", type=lambda s: [m.strip() for m in s.split(",")])
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "smoke")
    ap.add_argument("--prompt", default="v1", help="checker prompt version (see checker.PROMPTS)")
    ap.add_argument("--exclude-topics-from", type=Path,
                    help="sample.json of another run; its topics are left out (keeps dev and test apart)")
    args = ap.parse_args()
    asyncio.run(main_async(args))
    print((args.out / "results.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
