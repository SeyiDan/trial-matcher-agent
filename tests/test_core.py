"""Unit tests. No network and no model calls: the registry is mocked with httpx.MockTransport
and Claude with FakeBackend."""

import json

import httpx
import pytest

from trial_matcher.agent import ground_matches
from trial_matcher.baselines import bm25_scores
from trial_matcher.checker import Checker, RoutedChecker, Verdict, combine, verify_quotes
from trial_matcher.ctgov import CTGovClient, CTGovError, Trial, parse_study
from trial_matcher.evaluate import router_verdicts, score
from trial_matcher.llm import FakeBackend
from trial_matcher.metrics import classification, expected_grade, mean_ndcg, ndcg_at_k
from trial_matcher.tracing import Tracer
from trial_matcher.trec import LABELS, Pair, load_qrels, load_topics, sample_pairs

STUDY = {
    "protocolSection": {
        "identificationModule": {"nctId": "NCT00000001", "briefTitle": "Drug X for Type 2 Diabetes"},
        "statusModule": {"overallStatus": "RECRUITING"},
        "conditionsModule": {"conditions": ["Type 2 Diabetes"]},
        "eligibilityModule": {
            "eligibilityCriteria": "Inclusion Criteria:\n* Adults aged 18-65 with type 2 diabetes\n"
                                   "Exclusion Criteria:\n* Chronic kidney disease stage 4 or 5",
            "minimumAge": "18 Years", "maximumAge": "65 Years", "sex": "ALL",
        },
    }
}
TRIAL = parse_study(STUDY)
PATIENT = "58-year-old woman with type 2 diabetes on metformin."


# --- registry client -------------------------------------------------------------

def test_parse_study_fields():
    assert TRIAL.nct_id == "NCT00000001"
    assert TRIAL.conditions == ["Type 2 Diabetes"]
    assert TRIAL.minimum_age == "18 Years"
    assert "Chronic kidney disease" in TRIAL.eligibility_criteria
    assert "Drug X" in TRIAL.to_prompt_text()


def test_parse_study_tolerates_missing_modules():
    t = parse_study({"protocolSection": {"identificationModule": {"nctId": "NCT1"}}})
    assert t.nct_id == "NCT1" and t.eligibility_criteria == "" and t.conditions == []


def _client(handler, tmp_path=None, **kw):
    return CTGovClient(cache_dir=tmp_path, transport=httpx.MockTransport(handler), base_delay=0.0, **kw)


async def test_get_trial_retries_transient_errors_then_succeeds(tmp_path):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503)
        return httpx.Response(200, json=STUDY)

    async with _client(handler, tmp_path) as c:
        t = await c.get_trial("nct00000001")
        assert t.nct_id == "NCT00000001"
        assert c.stats["retries"] == 2
        # second call is served from the disk cache, no request
        await c.get_trial("NCT00000001")
        assert calls["n"] == 3 and c.stats["cache_hits"] == 1


async def test_get_trial_404_returns_none_and_is_cached(tmp_path):
    async with _client(lambda r: httpx.Response(404), tmp_path) as c:
        assert await c.get_trial("NCT404") is None
        assert await c.get_trial("NCT404") is None
        assert c.stats["requests"] == 1


async def test_get_trial_gives_up_after_max_retries():
    async with _client(lambda r: httpx.Response(500), None, max_retries=2) as c:
        with pytest.raises(CTGovError):
            await c.get_trial("NCT1")
        assert c.stats["requests"] == 3


async def test_timeouts_are_retried():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ReadTimeout("slow", request=request)
        return httpx.Response(200, json=STUDY)

    async with _client(handler) as c:
        assert (await c.get_trial("NCT00000001")).title.startswith("Drug X")


async def test_search_sends_filters():
    seen = {}

    def handler(request):
        seen.update(dict(request.url.params))
        return httpx.Response(200, json={"studies": [STUDY]})

    async with _client(handler) as c:
        res = await c.search_trials("diabetes", "metformin", page_size=500)
    assert [t.nct_id for t in res] == ["NCT00000001"]
    assert seen["query.cond"] == "diabetes" and seen["query.term"] == "metformin"
    assert seen["filter.overallStatus"] == "RECRUITING" and seen["pageSize"] == "100"


# --- benchmark data ------------------------------------------------------------------

def test_trec_files_load():
    topics, qrels = load_topics(), load_qrels()
    assert len(topics) == 75
    assert sum(len(v) for v in qrels.values()) == 35832
    assert set(LABELS.values()) == {lab for v in qrels.values() for lab in v.values()}


def test_sample_is_balanced_reproducible_and_respects_exclusions():
    qrels = load_qrels()
    a = sample_pairs(qrels, 5, 4, seed=1)
    b = sample_pairs(qrels, 5, 4, seed=1)
    assert a == b and len(a) == 60
    for topic in {p.topic_id for p in a}:
        labels = [p.label for p in a if p.topic_id == topic]
        assert all(labels.count(lab) == 4 for lab in LABELS.values())
    drop = {a[0].nct_id}
    c = sample_pairs(qrels, 5, 4, seed=1, exclude_ncts=drop)
    assert all(p.nct_id not in drop for p in c)


# --- checker and router ----------------------------------------------------------------

def responder(verdict, confidence, quote="Adults aged 18-65 with type 2 diabetes"):
    return lambda model, prompt: {"verdict": verdict, "confidence": confidence, "rationale": "r",
                                  "criteria": [{"quote": quote, "kind": "inclusion", "status": "met"}]}


async def test_checker_parses_and_verifies_quotes():
    v = await Checker(FakeBackend(responder("eligible", 0.9)), "haiku").check(PATIENT, TRIAL)
    assert v.ok and v.verdict == "eligible" and (v.quotes_found, v.quotes_total) == (1, 1)


async def test_checker_flags_invented_quote():
    v = await Checker(FakeBackend(responder("eligible", 0.9, quote="Must own a dog")), "haiku").check(PATIENT, TRIAL)
    assert (v.quotes_found, v.quotes_total) == (0, 1)


async def test_checker_rejects_invalid_verdict_and_clamps_confidence():
    bad = await Checker(FakeBackend(responder("maybe", 0.9)), "haiku").check(PATIENT, TRIAL)
    assert not bad.ok and "invalid verdict" in bad.error
    over = await Checker(FakeBackend(responder("excluded", 7)), "haiku").check(PATIENT, TRIAL)
    assert over.confidence == 1.0


async def test_router_keeps_confident_small_model_answer():
    fake = FakeBackend(responder("eligible", 0.95))
    r = await RoutedChecker(fake, threshold=0.8).check(PATIENT, TRIAL)
    assert not r.escalated and [m for m, _ in fake.calls] == ["haiku"]


async def test_router_escalates_low_confidence_and_failures():
    def resp(model, prompt):
        if model == "haiku":
            return {"verdict": "eligible", "confidence": 0.4, "criteria": [], "rationale": ""}
        return {"verdict": "excluded", "confidence": 0.9, "criteria": [], "rationale": ""}

    r = await RoutedChecker(FakeBackend(resp), threshold=0.8).check(PATIENT, TRIAL)
    assert r.escalated and r.final.verdict == "excluded" and r.reason.startswith("low_confidence")

    def failing_small(model, prompt):
        if model == "haiku":
            raise RuntimeError("overloaded")
        return {"verdict": "not_relevant", "confidence": 0.9, "criteria": [], "rationale": ""}

    r2 = await RoutedChecker(FakeBackend(failing_small)).check(PATIENT, TRIAL)
    assert r2.escalated and r2.reason == "first_model_failed" and r2.final.verdict == "not_relevant"


def test_combine_falls_back_to_first_answer_if_second_fails():
    first = Verdict("eligible", 0.5, model="haiku", cost_usd=0.01)
    second = Verdict(None, 0.0, model="sonnet", cost_usd=0.02, error="boom")
    r = combine(first, second, 0.8)
    assert r.final is first and r.cost_usd == pytest.approx(0.03)


def test_verify_quotes_ignores_case_and_punctuation():
    found, total = verify_quotes([{"quote": "adults AGED 18 65, with type-2 diabetes"}], TRIAL)
    assert (found, total) == (1, 1)


# --- metrics -------------------------------------------------------------------------

def test_classification_counts_failures_as_wrong():
    m = classification(["eligible", "excluded", "not_relevant", "eligible"],
                       ["eligible", "eligible", "not_relevant", None])
    assert m["accuracy"] == 0.5 and m["failed"] == 1
    assert m["per_class"]["eligible"]["precision"] == 0.5
    assert m["confusion"]["eligible"]["failed"] == 1


def test_ndcg_perfect_and_worst():
    assert ndcg_at_k([2, 1, 0]) == pytest.approx(1.0)
    assert ndcg_at_k([0, 1, 2]) < 1.0
    assert ndcg_at_k([0, 0]) == 0.0


def test_expected_grade_orders_verdicts():
    assert expected_grade("eligible", 0.9) > expected_grade("excluded", 0.9) > expected_grade("not_relevant", 0.9)
    assert expected_grade(None, 1.0) < 0


def test_mean_ndcg_averages_over_topics():
    rows = [{"topic_id": 1, "nct_id": "a", "label": "eligible", "score": 1},
            {"topic_id": 1, "nct_id": "b", "label": "not_relevant", "score": 0},
            {"topic_id": 2, "nct_id": "c", "label": "not_relevant", "score": 1},
            {"topic_id": 2, "nct_id": "d", "label": "eligible", "score": 0}]
    assert 0.5 < mean_ndcg(rows) < 1.0


def test_router_verdicts_match_live_rule_and_add_cost_only_when_escalated():
    pairs = [Pair(1, "A", "eligible"), Pair(1, "B", "excluded")]
    small = {"1|A": Verdict("eligible", 0.95, cost_usd=0.01), "1|B": Verdict("eligible", 0.5, cost_usd=0.01)}
    large = {"1|A": Verdict("eligible", 0.9, cost_usd=0.1), "1|B": Verdict("excluded", 0.9, cost_usd=0.1)}
    rv, rate = router_verdicts(pairs, small, large, 0.8)
    assert rate == 0.5
    assert rv["1|A"].cost_usd == pytest.approx(0.01) and rv["1|B"].cost_usd == pytest.approx(0.11)
    assert score(pairs, rv)["accuracy"] == 1.0


def test_bm25_prefers_matching_document():
    s = bm25_scores("type 2 diabetes metformin", ["diabetes trial metformin dosing", "asthma inhaler study"])
    assert s[0] > s[1] == 0


# --- agent guard rails and tracing ----------------------------------------------------------

def test_ground_matches_drops_unverified_and_uses_tool_verdicts():
    verdicts = {"NCT1": {"nct_id": "NCT1", "verdict": "excluded", "confidence": 0.7},
                "NCT2": {"nct_id": "NCT2", "verdict": "eligible", "confidence": 0.9}}
    final = {"matches": [
        {"nct_id": "nct1", "verdict": "eligible", "confidence": 0.99, "key_reasons": []},  # agent overstated
        {"nct_id": "NCT2", "verdict": "eligible", "confidence": 0.9, "key_reasons": []},
        {"nct_id": "NCT9", "verdict": "eligible", "confidence": 0.9, "key_reasons": []},  # never checked
    ]}
    out = ground_matches(final, verdicts)
    assert [m["nct_id"] for m in out["matches"]] == ["NCT2", "NCT1"]
    assert out["matches"][1]["verdict"] == "excluded"
    assert out["ungrounded_dropped"] == ["NCT9"]


def test_tracer_records_nesting_and_errors(tmp_path):
    tr = Tracer(tmp_path / "t.jsonl")
    with tr.span("outer") as out:
        out["x"] = 1
        with pytest.raises(ValueError):
            with tr.span("inner"):
                raise ValueError("bad")
    recs = [json.loads(line) for line in (tmp_path / "t.jsonl").read_text().splitlines()]
    inner, outer = recs
    assert inner["parent"] == outer["span"] and inner["status"] == "error" and "bad" in inner["error"]
    assert outer["x"] == 1 and outer["status"] == "ok"


def test_verify_quotes_accepts_quoted_trial_fields_but_not_patient_text():
    assert verify_quotes([{"quote": "Minimum age: 18 Years"}, {"quote": "Sex: ALL"}], TRIAL) == (2, 2)
    assert verify_quotes([{"quote": "58-year-old woman"}], TRIAL) == (0, 1)


def test_verify_quotes_keeps_comparison_signs():
    trial = parse_study({**STUDY, "protocolSection": {**STUDY["protocolSection"], "eligibilityModule": {
        **STUDY["protocolSection"].get("eligibilityModule", {}),
        "eligibilityCriteria": "Inclusion: Age &gt;= 18 years; HbA1c ≥ 7%. Exclusion: eGFR < 30"}}})
    assert verify_quotes([{"quote": "Age >= 18 years"}], trial) == (1, 1)
    assert verify_quotes([{"quote": "HbA1c >= 7%"}], trial) == (1, 1)   # "≥" and ">=" are the same sign
    assert verify_quotes([{"quote": "Age <= 18 years"}], trial) == (0, 1)  # flipped sign no longer passes
    assert verify_quotes([{"quote": "eGFR > 30"}], trial) == (0, 1)


def test_verify_quotes_handles_escaped_signs_in_registry_text():
    trial = parse_study({**STUDY, "protocolSection": {**STUDY["protocolSection"], "eligibilityModule": {
        **STUDY["protocolSection"].get("eligibilityModule", {}),
        "eligibilityCriteria": r"* Creatinine clearance \>= 45 ml/min (obtained =\< 14 days prior)"}}})
    assert verify_quotes([{"quote": "Creatinine clearance >= 45 ml/min (obtained =< 14 days prior)"}], trial) == (1, 1)
