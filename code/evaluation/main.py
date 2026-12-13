#!/usr/bin/env python3
"""Evaluator for the HackerRank Orchestrate (Dec 2026) campaign-plan agent.

Run from the repository root, after generating the agent output:

    python3 code/main.py
    python3 code/evaluation/main.py

Reads the scored requests and the generated ``output.csv``, independently
recomputes the evidence from the SQLite stores in ``dataset/`` (it does
not import or trust the agent's internals), and writes:

* ``evaluation/evaluation.md`` -- one verdict per scored ``case_id``
  (PASS / PASS_WITH_WARNINGS / FAIL) with the failed or warned checks and
  the reason, plus a summary and the method.
* ``evaluation/usage_report.md`` -- model/token/cost report for the run
  that produced the evaluated CSV.  The agent in ``code/main.py`` is a
  deterministic, stdlib-only program: it makes no model calls, so the
  honest report is 0 calls / 0 tokens / $0.  The ``--model-*`` /
  ``--*-tokens`` flags exist so a future LLM-backed agent can report its
  real usage instead of fabricating numbers here.

Checks (per case)
-----------------
Evidence
  E1 coverage/cutoff scope: decision_metrics covers exactly the eligible
     campaign candidates recomputed from the case scopes at ``as_of``.
  E2 citations: every ``evidence_refs`` source exists and no cited
     report/limit/segment was reported after the ``as_of`` cutoff.
Reasoning
  R1 primary metric: name/value/status match an independent recomputation
     (projected values are accepted for signed fixed-block requests).
  R2 secondary metric: rate, status, operator, limit and ``meets_limit``
     match; numerator/denominator, when present, must match.
  R3 analyzed comparisons: comparison/arm IDs must match ``ab_tests``
     deliveries among the case candidates at the cutoff.
  R4 proposed tests: required when the request asks for one; arms/varied/
     held_fixed/decision_rule must be present and the decision rule must
     reference the secondary limit.  When the request states a per-arm
     price, ``estimated_cost_usd`` (both arms), ``available_for_test_usd``
     (budget left after rollout) and ``fits_budget`` must reconcile.
  R5 creative recommendations: required alongside a proposed test; the
     cited video segment (if any) must exist at the cutoff and the quoted
     timestamp range must lie inside it.
Decision
  D1 budget: allocations + unallocated == request budget, all amounts > 0.
  D2 caps: per-scope totals within scope caps (a NULL scope cap means no
     scope-level cap, not $0); per-(ad, scope) allocations within the
     latest signed ad-limit cap at the cutoff; any shared cap over two ads
     stated in the request text (latest amount effective at the cutoff).
  D3 eligibility: every funded placement is an eligible campaign candidate
     whose primary result is confirmed (or a positive projection for a
     fixed block), whose secondary result *meets* the limit, and which
     satisfies any "at least N confirmed outcomes" rule in the request.
  D4 objective consistency: allocations equal an independent greedy /
     fixed-block recomputation for the request's objective.  Skipped
     (warning) for bundle-style requests whose fixed options are stated
     only in the question text.
  D5 leftover budget: any unallocated amount must be genuinely
     unspendable -- no passing candidate with scope/ad/shared room left.
  R6 rationale (warning only): a rationale is present and names funded ads.

The evaluator also calibrates itself against the worked sample plans
(``dataset/sample_marketing_requests.csv`` + ``dataset/sample_output.csv``)
when those files are present, and reports the calibration result at the
top of ``evaluation.md``.  Exit code is non-zero with ``--strict`` when
any scored case FAILs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

PASS, WARN, FAIL = "PASS", "PASS_WITH_WARNINGS", "FAIL"

PROPOSE_RE = re.compile(
    r"(propose|draft a controlled test|specify a follow-up|opening-shot test|"
    r"opening edit|testable sentence|sketch[^.]*test|design[^.]*test|future test)",
    re.I,
)
FIXED_BLOCK_PHRASES = ("full-budget alternatives", "at most one complete block", "no partial blocks")
BUNDLE_PHRASES = ("cannot be prorated", "fixed booking options")


def num(value):
    if value is None:
        return None
    rounded = round(float(value), 2)
    return int(rounded) if rounded == int(rounded) else rounded


def approx(a, b, tol=0.011):
    if a is None or b is None:
        return a is b
    return abs(float(a) - float(b)) <= tol


def load_table(dataset_dir: Path, db_name: str, table: str) -> list[dict]:
    con = sqlite3.connect(f"file:{dataset_dir / db_name}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute(f"SELECT * FROM {table}")]
    finally:
        con.close()


# --------------------------------------------------------------------------
# independent evidence recomputation
# --------------------------------------------------------------------------

def parse_question_unit_values(question: str, as_of: str) -> dict[str, float]:
    m = re.search(r"effective on (\d{4}-\d{2}-\d{2})[^.]*?(?:are|is)\s+(.*?)(?:\.|$)", question)
    if not m or m.group(1) > as_of:
        return {}
    return {ad: float(amount) for amount, ad in
            re.findall(r"\$([\d.]+)(?:\s+per qualifying \w+)?\s+for\s+(ad_\d+)", m.group(2))}


def parse_limit_contribution(reason: str):
    m = re.search(r"[Cc]ontribution is \$([\d.]+) per qualifying", reason or "")
    return float(m.group(1)) if m else None


def parse_per_arm_price(question: str):
    for pat in (r"\$([\d.]+)[^.]{0,40}?\bper (?:proposed test |test )?arm\b",
                r"\$([\d.]+)[^.]{0,40}?\bfor each arm\b",
                r"\bper-arm[^.]{0,40}?\$([\d.]+)"):
        m = re.search(pat, question, flags=re.I)
        if m:
            return float(m.group(1))
    return None


def parse_one_time_fee(question: str):
    m = re.search(r"one-time \$([\d.]+)[^.]{0,20}?fee", question, re.I)
    return float(m.group(1)) if m else 0.0


def parse_shared_cap(question: str, as_of: str):
    """Shared cap over two ads stated in the request text, e.g.
    'The shared cap covers ad_135 and ad_136 together. The shared cap
    published and effective on 2026-10-05 is $110.'  Latest amount
    effective on or before as_of wins.  Returns (ads, cap) or None."""
    m = re.search(r"shared cap covers (ad_\d+) and (ad_\d+) together", question, re.I)
    if not m:
        return None
    amounts = [(d, float(a)) for d, a in re.findall(
        r"shared cap published and effective on (\d{4}-\d{2}-\d{2}) (?:was|is) \$([\d.]+)", question, re.I)
        if d <= as_of]
    if not amounts:
        return None
    amounts.sort()
    return (m.group(1), m.group(2)), amounts[-1][1]


def wants_proposed_test(question: str, cands) -> bool:
    """Whether the request asks for a proposed (future) comparison.
    Conditional template: 'Recommend a follow-up creative test for ad_X
    only if the current cohort has a settled count of zero' -- only when
    that ad's recomputed outcome count is a settled zero."""
    q = question.lower()
    if "give a clean comparison if needed" in q:
        return False
    m = re.search(r"recommend a follow-up creative test for (ad_\d+) only if[^.]*count of zero", question, re.I)
    if m:
        named = [c for c in cands if c["ad_variant_id"] == m.group(1)]
        return bool(named) and all(not c["outcome_pending"] and c["qualifying_outcomes"] == 0 for c in named)
    if PROPOSE_RE.search(question):
        return True
    if re.search(r"\b(recommend|design|specify|draft|describe)\b[^.]{0,60}\b(test|a/b|comparison|experiment)\b", question, re.I):
        return True
    return bool(re.search(r"\bwhat a/b test would\b|\bhow would you test\b", question, re.I))


def parse_timestamp(text: str):
    """'00:07.8' -> 7800 ms; None when the text is not a timestamp."""
    m = re.fullmatch(r"(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?", text.strip())
    if not m:
        return None
    frac = (m.group(3) or "").ljust(3, "0")
    return int(m.group(1)) * 60000 + int(m.group(2)) * 1000 + (int(frac) if frac else 0)


class Evidence:
    def __init__(self, dataset_dir: Path):
        self.ads = {r["ad_id"]: r for r in load_table(dataset_dir, "ads.sqlite", "ads")}
        self.scopes_by_case: dict[str, list[dict]] = defaultdict(list)
        self.scope_by_id = {}
        for r in load_table(dataset_dir, "case_scopes.sqlite", "case_scopes"):
            self.scope_by_id[r["scope_id"]] = r
            if r["case_id"]:
                self.scopes_by_case[r["case_id"]].append(r)
        self.deliveries_by_scope = defaultdict(list)
        self.delivery_by_id = {}
        for r in load_table(dataset_dir, "delivery_report.sqlite", "delivery_report"):
            self.deliveries_by_scope[r["scope_id"]].append(r)
            self.delivery_by_id[r["delivery_id"]] = r
        self.outcomes_by_delivery = defaultdict(list)
        self.outcome_by_id = {}
        for r in load_table(dataset_dir, "outcome_reports.sqlite", "outcome_reports"):
            self.outcomes_by_delivery[r["delivery_id"]].append(r)
            self.outcome_by_id[r["report_id"]] = r
        self.secondary_by_delivery = defaultdict(list)
        self.secondary_by_id = {}
        for r in load_table(dataset_dir, "secondary_reports.sqlite", "secondary_reports"):
            self.secondary_by_delivery[r["delivery_id"]].append(r)
            self.secondary_by_id[r["report_id"]] = r
        self.limits_by_pair = defaultdict(list)
        self.limit_by_id = {}
        for r in load_table(dataset_dir, "ad_limits.sqlite", "ad_limits"):
            self.limits_by_pair[(r["scope_id"], r["ad_id"])].append(r)
            self.limit_by_id[r["limit_id"]] = r
        self.ab_by_delivery = defaultdict(list)
        self.ab_by_comparison = defaultdict(list)
        for r in load_table(dataset_dir, "ab_tests.sqlite", "ab_tests"):
            self.ab_by_delivery[r["delivery_id"]].append(r)
            self.ab_by_comparison[r["comparison_id"]].append(r)
        self.segment_by_id = {}
        for r in load_table(dataset_dir, "video_segment_metrics.sqlite", "video_segment_metrics"):
            self.segment_by_id[r["segment_report_id"]] = r

    def ad_limit(self, scope_id, ad_id, as_of):
        rows = [r for r in self.limits_by_pair.get((scope_id, ad_id), [])
                if r["effective_on"] <= as_of and r["reported_on"] <= as_of]
        return max(rows, key=lambda r: (r["effective_on"], r["reported_on"], r["limit_id"])) if rows else None

    def candidates(self, req) -> list[dict]:
        as_of = req["as_of"]
        pooled: dict[tuple[str, str], dict] = {}
        for scope in self.scopes_by_case.get(req["case_id"], []):
            if scope["eligible"] != 1:
                continue
            for delivery in self.deliveries_by_scope.get(scope["scope_id"], []):
                ad = self.ads.get(delivery["ad_id"])
                if not ad or ad["campaign_id"] != req["campaign_id"] or ad["ad_source"] != "campaign":
                    continue
                outcomes = [r for r in self.outcomes_by_delivery.get(delivery["delivery_id"], [])
                            if r["event"] == req["success_event"] and r["reported_on"] <= as_of]
                if not outcomes:
                    continue
                outcome = max(outcomes, key=lambda r: (r["reported_on"], r["report_id"]))
                secs = [r for r in self.secondary_by_delivery.get(delivery["delivery_id"], [])
                        if r["metric"] == req["secondary_metric"] and r["reported_on"] <= as_of]
                secondary = max(secs, key=lambda r: (r["reported_on"], r["report_id"])) if secs else None
                cand = pooled.setdefault((delivery["ad_id"], scope["scope_id"]), {
                    "ad_variant_id": delivery["ad_id"], "scope_id": scope["scope_id"], "scope": scope,
                    "delivery_ids": [], "spend_usd": 0.0, "qualifying_outcomes": 0,
                    "outcome_pending": False, "secondary_reports": [],
                })
                cand["delivery_ids"].append(delivery["delivery_id"])
                cand["spend_usd"] += float(delivery["spend_usd"] or 0)
                cand["outcome_pending"] = cand["outcome_pending"] or outcome["count"] is None
                if outcome["count"] is not None:
                    cand["qualifying_outcomes"] += int(outcome["count"])
                if secondary is not None:
                    cand["secondary_reports"].append(secondary)

        question_values = parse_question_unit_values(req["question"], as_of)
        incentive = float(req["incentive_cost_usd"]) if req["incentive_cost_usd"] else 0.0
        limit = float(req["secondary_limit_pct"]) if req["secondary_limit_pct"] else None

        for cand in pooled.values():
            cand["spend_usd"] = round(cand["spend_usd"], 2)
            cand["ad_limit"] = self.ad_limit(cand["scope_id"], cand["ad_variant_id"], as_of)
            cand["ad_cap_usd"] = cand["ad_limit"]["max_spend_usd"] if cand["ad_limit"] else None

            # secondary
            cand["secondary"] = {"name": req["secondary_metric"], "value": None, "unit": "percent",
                                 "status": "unavailable", "operator": req["secondary_operator"],
                                 "limit": num(limit), "meets_limit": None}
            reps = cand["secondary_reports"]
            if reps and not any(r["numerator"] is None for r in reps):
                den = sum(r["denominator"] or 0 for r in reps)
                if den:
                    n = sum(r["numerator"] for r in reps)
                    value = round(100.0 * n / den, 2)
                    cand["secondary"].update(value=value, status="confirmed", numerator=n, denominator=den)
                    if limit is not None:
                        cand["secondary"]["meets_limit"] = (value <= limit if req["secondary_operator"] == "<=" else value >= limit)
            elif reps:
                cand["secondary"]["status"] = "pending"

            # primary (historical)
            unit = None
            if req["objective"] == "net_value":
                if req["outcome_value_usd"]:
                    unit = float(req["outcome_value_usd"])
                elif cand["ad_variant_id"] in question_values:
                    unit = question_values[cand["ad_variant_id"]]
                elif cand["ad_limit"]:
                    unit = parse_limit_contribution(cand["ad_limit"]["reason"])
            cand["unit_value"] = unit
            count, spend = cand["qualifying_outcomes"], cand["spend_usd"]
            primary = {"name": req["objective"], "value": None,
                       "unit": "count" if req["objective"] == "max_confirmed_outcomes" else "USD",
                       "status": "pending" if cand["outcome_pending"] else "confirmed"}
            if not cand["outcome_pending"]:
                if req["objective"] == "cost_per_outcome":
                    primary["value"] = num(spend / count) if count else None
                    if not count:
                        primary["status"] = "unavailable"
                elif req["objective"] == "net_value":
                    if unit is None:
                        primary["status"] = "unavailable"
                    else:
                        primary["value"] = num(count * (unit - incentive) - spend)
                else:
                    primary["value"] = count
            cand["primary"] = primary

            # fixed-block projection (when the request is a signed block case)
            cand["projected_outcomes"] = None
            cand["projected_net_value"] = None
            if cand["ad_cap_usd"] is not None and spend:
                projected = math.floor(float(cand["ad_cap_usd"]) * count / spend)
                cand["projected_outcomes"] = projected
                if unit is not None:
                    cand["projected_net_value"] = round(projected * (unit - incentive) - float(cand["ad_cap_usd"]), 2)
        return sorted(pooled.values(), key=lambda c: (c["scope_id"], c["ad_variant_id"]))

    def expected_allocations(self, req, cands):
        """Independent greedy / fixed-block allocation for comparison (D4)."""
        budget = float(req["budget_usd"] or 0)
        min_count = None
        m = re.search(r"at least (\d+) confirmed outcomes", req["question"], re.I)
        if m:
            min_count = int(m.group(1))
        passing = [c for c in cands
                   if c["primary"]["status"] == "confirmed" and c["primary"]["value"] is not None
                   and c["secondary"]["meets_limit"] is True
                   and (min_count is None or c["qualifying_outcomes"] >= min_count)]
        if any(p in req["question"].lower() for p in FIXED_BLOCK_PHRASES):
            best, best_key = None, None
            for cand in passing:
                price = cand["ad_cap_usd"]
                if price is None or price > budget or cand["projected_outcomes"] is None:
                    continue
                if req["objective"] == "net_value":
                    if cand["projected_net_value"] is None or cand["projected_net_value"] <= 0:
                        continue
                    key = (cand["projected_net_value"], -price)
                else:
                    key = (cand["projected_outcomes"], -price)
                if best_key is None or key > best_key or (key == best_key and
                        (cand["ad_variant_id"], cand["scope_id"]) < (best["ad_variant_id"], best["scope_id"])):
                    best, best_key = cand, key
            if best is None:
                return []
            return [(best["ad_variant_id"], best["scope_id"], float(best["ad_cap_usd"]))]

        if req["objective"] == "cost_per_outcome":
            ranked = sorted(passing, key=lambda c: (c["primary"]["value"], c["ad_variant_id"], c["scope_id"]))
        elif req["objective"] == "net_value":
            ranked = sorted(passing, key=lambda c: (-(c["primary"]["value"] / c["spend_usd"]) if c["spend_usd"] else 0,
                                                    c["ad_variant_id"], c["scope_id"]))
        else:
            ranked = sorted(passing, key=lambda c: (-c["qualifying_outcomes"],
                                                    c["spend_usd"] / c["qualifying_outcomes"] if c["qualifying_outcomes"] else math.inf,
                                                    c["ad_variant_id"], c["scope_id"]))
        # An eligible scope with max_spend_usd NULL has no scope-level cap
        # (bounded only by the request budget and any ad cap) -- it is NOT $0.
        room = {s["scope_id"]: (float(s["max_spend_usd"]) if s["max_spend_usd"] is not None else math.inf)
                for s in self.scopes_by_case.get(req["case_id"], []) if s["eligible"] == 1}
        shared = parse_shared_cap(req["question"], req["as_of"])
        shared_left = shared[1] if shared else None
        result, remaining = [], budget
        for cand in ranked:
            if remaining <= 0:
                break
            amount = min(remaining, room.get(cand["scope_id"], 0.0))
            if cand["ad_cap_usd"] is not None:
                amount = min(amount, float(cand["ad_cap_usd"]))
            if shared_left is not None and cand["ad_variant_id"] in shared[0]:
                amount = min(amount, shared_left)
            if amount > 0:
                result.append((cand["ad_variant_id"], cand["scope_id"], float(amount)))
                room[cand["scope_id"]] -= amount
                remaining -= amount
                if shared_left is not None and cand["ad_variant_id"] in shared[0]:
                    shared_left -= amount
        return result


# --------------------------------------------------------------------------
# per-case evaluation
# --------------------------------------------------------------------------

class Check:
    def __init__(self, check_id, status, detail):
        self.check_id, self.status, self.detail = check_id, status, detail


def evaluate_case(req, row, ev: Evidence) -> dict:
    checks: list[Check] = []
    as_of = req["as_of"]
    cands = ev.candidates(req)
    by_key = {(c["ad_variant_id"], c["scope_id"]): c for c in cands}
    fixed_block = any(p in req["question"].lower() for p in FIXED_BLOCK_PHRASES)
    bundle_case = any(p in req["question"].lower() for p in BUNDLE_PHRASES)
    min_count_m = re.search(r"at least (\d+) confirmed outcomes", req["question"], re.I)
    min_count = int(min_count_m.group(1)) if min_count_m else None

    if row is None:
        return {"case_id": req["case_id"], "verdict": FAIL,
                "checks": [Check("E0", FAIL, "no output row for this scored case")]}

    def parse(cell, name):
        try:
            value = json.loads(cell) if cell else []
            if not isinstance(value, list):
                checks.append(Check(name, FAIL, f"{name}: cell is not a JSON array"))
                return []
            return value
        except (json.JSONDecodeError, TypeError) as exc:
            checks.append(Check(name, FAIL, f"{name}: invalid JSON ({exc})"))
            return []

    allocations = parse(row.get("allocations_json"), "D1")
    metrics = parse(row.get("decision_metrics_json"), "R1")
    creative = parse(row.get("creative_recommendations_json"), "R5")
    comparisons = parse(row.get("comparisons_json"), "R4")
    evidence_refs = parse(row.get("evidence_refs_json"), "E2")
    try:
        unallocated = float(row.get("unallocated_budget_usd"))
    except (TypeError, ValueError):
        unallocated = None
        checks.append(Check("D1", FAIL, "unallocated_budget_usd is not numeric"))

    # E1 coverage
    metric_keys = [(m.get("ad_variant_id"), (m.get("scope") or {}).get("scope_id")) for m in metrics]
    expected_keys = {(c["ad_variant_id"], c["scope_id"]) for c in cands}
    if set(metric_keys) == expected_keys and len(metric_keys) == len(expected_keys):
        checks.append(Check("E1", PASS, f"decision_metrics covers all {len(expected_keys)} eligible campaign candidates"))
    else:
        missing = sorted(expected_keys - set(metric_keys))
        extra = sorted(set(metric_keys) - expected_keys)
        checks.append(Check("E1", FAIL, f"candidate coverage mismatch; missing={missing[:4]} extra={extra[:4]}"))

    # E2 citations
    e2_problems = []
    for ref in evidence_refs:
        sid = ref.get("source_id") or ""
        if sid.startswith("outcome-report_"):
            rec = ev.outcome_by_id.get(sid)
            if rec is None or rec["reported_on"] > as_of:
                e2_problems.append(f"{sid} not available at cutoff")
        elif sid.startswith("secondary-report_"):
            rec = ev.secondary_by_id.get(sid)
            if rec is None or rec["reported_on"] > as_of:
                e2_problems.append(f"{sid} not available at cutoff")
        elif sid.startswith("ad-limit_"):
            rec = ev.limit_by_id.get(sid)
            if rec is None or rec["effective_on"] > as_of or rec["reported_on"] > as_of:
                e2_problems.append(f"{sid} not effective/reported at cutoff")
        elif sid.startswith("video-segment_"):
            rec = ev.segment_by_id.get(sid)
            if rec is None or rec["reported_on"] > as_of:
                e2_problems.append(f"{sid} not available at cutoff")
        elif sid.startswith("delivery_"):
            if sid not in ev.delivery_by_id:
                e2_problems.append(f"{sid} unknown delivery")
        elif sid.startswith("ab-test_"):
            if sid not in ev.ab_by_comparison:
                e2_problems.append(f"{sid} unknown comparison")
        elif sid.startswith("scope_"):
            if sid not in ev.scope_by_id or ev.scope_by_id[sid]["case_id"] != req["case_id"]:
                e2_problems.append(f"{sid} is not a scope of this case")
        elif sid.startswith("ad_"):
            if sid not in ev.ads:
                e2_problems.append(f"{sid} unknown ad")
        elif sid == req["case_id"]:
            pass
        else:
            e2_problems.append(f"unknown source_id {sid!r}")
    if not evidence_refs:
        checks.append(Check("E2", WARN, "no evidence_refs cited"))
    elif e2_problems:
        checks.append(Check("E2", FAIL, "; ".join(e2_problems[:4])))
    else:
        checks.append(Check("E2", PASS, f"{len(evidence_refs)} citations all exist and are available at {as_of}"))

    # R1/R2 metric values
    r1_problems, r2_problems = [], []
    for m in metrics:
        key = (m.get("ad_variant_id"), (m.get("scope") or {}).get("scope_id"))
        cand = by_key.get(key)
        if cand is None:
            continue
        got_p, exp_p = m.get("primary") or {}, cand["primary"]
        projected_ok = (
            fixed_block and got_p.get("status") == "projected" and (
                approx(got_p.get("value"), cand["projected_net_value"] if req["objective"] == "net_value" else cand["projected_outcomes"])
            )
        )
        if not (got_p.get("name") == exp_p["name"] and got_p.get("status") == exp_p["status"]
                and approx(got_p.get("value"), exp_p["value"])) and not projected_ok:
            r1_problems.append(f"{key}: primary {got_p} != recomputed {exp_p}")
        got_s, exp_s = m.get("secondary") or {}, cand["secondary"]
        r2_bad = not (got_s.get("name") == exp_s["name"] and got_s.get("status") == exp_s["status"]
                      and got_s.get("operator") == exp_s["operator"]
                      and approx(got_s.get("value"), exp_s["value"])
                      and approx(got_s.get("limit"), exp_s["limit"])
                      and got_s.get("meets_limit") == exp_s["meets_limit"])
        if not r2_bad and "numerator" in got_s:
            r2_bad = got_s.get("numerator") != exp_s.get("numerator") or got_s.get("denominator") != exp_s.get("denominator")
        if r2_bad:
            r2_problems.append(f"{key}: secondary {got_s} != recomputed {exp_s}")
    checks.append(Check("R1", FAIL if r1_problems else PASS,
                        "; ".join(r1_problems[:3]) or "primary metrics recompute correctly"))
    checks.append(Check("R2", FAIL if r2_problems else PASS,
                        "; ".join(r2_problems[:3]) or "secondary metrics and limit checks recompute correctly"))

    # R3 analyzed comparisons
    candidate_deliveries = {d for c in cands for d in c["delivery_ids"]}
    r3_problems = []
    for comp in comparisons:
        if comp.get("status") != "analyzed":
            continue
        cid = comp.get("comparison_id")
        db_rows = [r for r in ev.ab_by_comparison.get(cid, [])
                   if r["delivery_id"] in candidate_deliveries and r["reported_on"] <= as_of]
        db_arms = sorted({r["arm_id"] for r in db_rows})
        if not db_rows:
            r3_problems.append(f"{cid}: no deliveries for this case at cutoff in ab_tests")
        elif sorted(comp.get("arms") or []) != db_arms:
            r3_problems.append(f"{cid}: arms {comp.get('arms')} != ab_tests arms {db_arms}")
        if not comp.get("finding"):
            r3_problems.append(f"{cid}: analyzed comparison has no finding")
    # Coverage: every completed comparison with at least two arms among this
    # case's candidates at the cutoff must be reported, even when the
    # question does not use the words test/comparison (e.g. "credits a
    # single creative edit -- what can we claim?").
    reported_ids = {c.get("comparison_id") for c in comparisons if c.get("status") == "analyzed"}
    for comp_id, comp_rows in ev.ab_by_comparison.items():
        arms_at_cutoff = {r["arm_id"] for r in comp_rows
                          if r["delivery_id"] in candidate_deliveries and r["reported_on"] <= as_of}
        if len(arms_at_cutoff) >= 2 and comp_id not in reported_ids:
            r3_problems.append(f"{comp_id}: completed comparison among candidates not reported")
    checks.append(Check("R3", FAIL if r3_problems else PASS,
                        "; ".join(r3_problems[:3]) or "analyzed comparisons match ab_tests and cover every completed comparison among candidates"))

    # R4 proposed tests / R5 creative
    wants_test = wants_proposed_test(req["question"], cands)
    proposed = [c for c in comparisons if c.get("status") == "proposed"]
    per_arm = parse_per_arm_price(req["question"])
    r4_problems, r4_warns = [], []
    if wants_test and not proposed:
        r4_problems.append("request asks for a test/proposal but none is proposed")
    for comp in proposed:
        for field in ("arms", "varied", "held_fixed"):
            if not comp.get(field):
                r4_problems.append(f"proposed comparison missing {field}")
        rule = comp.get("decision_rule") or ""
        limit_txt = str(num(float(req["secondary_limit_pct"]))) if req["secondary_limit_pct"] else ""
        if limit_txt and limit_txt not in rule:
            r4_warns.append("decision_rule does not state the secondary limit value")
        if per_arm is not None:
            fee = parse_one_time_fee(req["question"])
            estimated = 2 * per_arm + fee
            if not approx(comp.get("estimated_cost_usd"), estimated):
                r4_problems.append(f"estimated_cost_usd {comp.get('estimated_cost_usd')} != 2 x per-arm ${num(per_arm)} + one-time fee ${num(fee)}")
            if unallocated is not None and not approx(comp.get("available_for_test_usd"), unallocated):
                r4_problems.append("available_for_test_usd != unallocated_budget_usd")
            if comp.get("fits_budget") is not None and unallocated is not None:
                if bool(comp["fits_budget"]) != (estimated <= unallocated + 1e-9):
                    r4_problems.append("fits_budget inconsistent with estimated cost vs available budget")
    if proposed and not wants_test:
        r4_warns.append("proposed comparison present although the request does not ask for one in text")
    checks.append(Check("R4", FAIL if r4_problems else (WARN if r4_warns else PASS),
                        "; ".join((r4_problems + r4_warns)[:3]) or "proposed test design (or its absence) matches the request"))

    r5_problems, r5_warns = [], []
    if wants_test and proposed and not creative:
        r5_problems.append("test proposed but no creative recommendation")
    for rec_ in creative:
        ad_id = rec_.get("ad_variant_id")
        if ad_id is not None:
            ad = ev.ads.get(ad_id)
            if ad is None or ad["campaign_id"] != req["campaign_id"] or ad["ad_source"] != "campaign":
                r5_problems.append(f"creative ad {ad_id} is not a campaign ad for this request")
        if not rec_.get("element") or not rec_.get("proposed_change"):
            r5_problems.append("creative recommendation missing element/proposed_change")
        seg = ev.segment_by_id.get(rec_.get("source_id") or "")
        if seg is not None:
            if seg["reported_on"] > as_of:
                r5_problems.append(f"segment {seg['segment_report_id']} reported after cutoff")
            ref = str(rec_.get("reference") or "")
            m = re.search(r"(\d{1,2}:\d{2}(?:\.\d+)?)\s*[–-]\s*(\d{1,2}:\d{2}(?:\.\d+)?)", ref)
            if m:
                start, end = parse_timestamp(m.group(1)), parse_timestamp(m.group(2))
                if start is None or end is None or start < seg["segment_start_ms"] or end > seg["segment_end_ms"]:
                    r5_problems.append(f"timestamp {ref} outside segment {seg['segment_report_id']} bounds")
    checks.append(Check("R5", FAIL if r5_problems else (WARN if r5_warns else PASS),
                        "; ".join((r5_problems + r5_warns)[:3]) or "creative recommendations are grounded (or none claimed)"))

    # D1 budget
    d1_problems = []
    total = 0.0
    for a in allocations:
        try:
            amount = float(a.get("allocation_usd"))
        except (TypeError, ValueError):
            d1_problems.append(f"non-numeric allocation {a}")
            continue
        total += amount
        if amount <= 0:
            d1_problems.append(f"non-positive allocation {a}")
    budget = float(req["budget_usd"] or 0)
    if unallocated is None or not approx(total + unallocated, budget, tol=0.01):
        d1_problems.append(f"allocations ${num(total)} + unallocated ${num(unallocated)} != budget ${num(budget)}")
    checks.append(Check("D1", FAIL if d1_problems else PASS,
                        "; ".join(d1_problems[:3]) or f"allocations ${num(total)} + unallocated ${num(unallocated)} reconcile to budget ${num(budget)}"))

    # D2 caps + D3 eligibility
    d2_problems, d3_problems = [], []
    per_scope = Counter()
    for a in allocations:
        ad_id, scope_id = a.get("ad_variant_id"), (a.get("scope") or {}).get("scope_id")
        amount = float(a.get("allocation_usd") or 0)
        per_scope[scope_id] += amount
        cand = by_key.get((ad_id, scope_id))
        scope = ev.scope_by_id.get(scope_id)
        if scope is None or scope["eligible"] != 1:
            d3_problems.append(f"{ad_id}/{scope_id}: funded scope is not eligible")
        if cand is None:
            d3_problems.append(f"{ad_id}/{scope_id}: funded candidate not in eligible campaign evidence")
            continue
        if cand["ad_cap_usd"] is not None and amount > float(cand["ad_cap_usd"]) + 1e-9:
            d2_problems.append(f"{ad_id}/{scope_id}: ${num(amount)} exceeds ad cap ${num(cand['ad_cap_usd'])} ({cand['ad_limit']['limit_id']})")
        if cand["secondary"]["meets_limit"] is not True:
            d3_problems.append(f"{ad_id}/{scope_id}: secondary {cand['secondary']['status']}={cand['secondary']['value']} does not confirm a pass")
        if fixed_block:
            proj_ok = cand["projected_outcomes"] is not None and (
                cand["projected_net_value"] > 0 if req["objective"] == "net_value" and cand["projected_net_value"] is not None
                else cand["projected_outcomes"] > 0)
            if not proj_ok:
                d3_problems.append(f"{ad_id}/{scope_id}: fixed block projection is not positive")
        elif cand["primary"]["status"] != "confirmed" or cand["primary"]["value"] is None:
            d3_problems.append(f"{ad_id}/{scope_id}: primary result is {cand['primary']['status']}, not confirmed")
        if min_count is not None and cand["qualifying_outcomes"] < min_count:
            d3_problems.append(f"{ad_id}/{scope_id}: {cand['qualifying_outcomes']} outcomes < required minimum {min_count}")
    for scope_id, amount in per_scope.items():
        scope = ev.scope_by_id.get(scope_id)
        if scope and scope["max_spend_usd"] is not None and amount > float(scope["max_spend_usd"]) + 1e-9:
            d2_problems.append(f"{scope_id}: ${num(amount)} exceeds scope cap ${num(scope['max_spend_usd'])}")
    shared_cap = parse_shared_cap(req["question"], req["as_of"])
    if shared_cap:
        shared_ads, shared_limit = shared_cap
        shared_total = sum(float(a.get("allocation_usd") or 0) for a in allocations
                           if a.get("ad_variant_id") in shared_ads)
        if shared_total > shared_limit + 1e-9:
            d2_problems.append(
                f"shared cap for {'+'.join(shared_ads)}: ${num(shared_total)} exceeds ${num(shared_limit)} stated in the request")
    checks.append(Check("D2", FAIL if d2_problems else PASS,
                        "; ".join(d2_problems[:3]) or "allocations respect scope and ad caps"))
    checks.append(Check("D3", FAIL if d3_problems else PASS,
                        "; ".join(d3_problems[:3]) or "every funded placement is eligible, confirmed and within the secondary limit"))

    # D4 objective consistency / optimality
    if bundle_case:
        checks.append(Check("D4", WARN, "bundle-style fixed options are stated in the question text; "
                                        "optimality not recomputed (budget/caps/secondary still checked)"))
    else:
        expected = sorted(ev.expected_allocations(req, cands))
        got = sorted((a.get("ad_variant_id"), (a.get("scope") or {}).get("scope_id"),
                      float(a.get("allocation_usd") or 0)) for a in allocations)
        if len(got) == len(expected) and all(g[0] == e[0] and g[1] == e[1] and approx(g[2], e[2], tol=0.01)
                                             for g, e in zip(got, expected)):
            checks.append(Check("D4", PASS, "allocations match the independent objective recomputation"))
        else:
            checks.append(Check("D4", FAIL, f"allocations differ from independent recomputation; expected {expected[:4]} got {got[:4]}"))

    # D5 leftover budget must be genuinely unspendable: no passing candidate
    # with scope/ad/shared room left.  (Fixed blocks may legitimately leave
    # a remainder smaller than any remaining block price; bundles skipped.)
    if fixed_block or bundle_case or unallocated is None:
        checks.append(Check("D5", PASS, "leftover-budget check not applicable (fixed-block/bundle case)"))
    elif unallocated <= 0.01:
        checks.append(Check("D5", PASS, "budget fully allocated"))
    else:
        allocated_by_pair = Counter()
        for a in allocations:
            allocated_by_pair[(a.get("ad_variant_id"), (a.get("scope") or {}).get("scope_id"))] += float(a.get("allocation_usd") or 0)
        shared_left = None
        if shared_cap:
            shared_left = shared_cap[1] - sum(float(a.get("allocation_usd") or 0) for a in allocations
                                              if a.get("ad_variant_id") in shared_cap[0])
        stranded = []
        for cand in cands:
            if cand["primary"]["status"] != "confirmed" or cand["primary"]["value"] is None:
                continue
            if cand["secondary"]["meets_limit"] is not True:
                continue
            if min_count is not None and cand["qualifying_outcomes"] < min_count:
                continue
            scope = cand["scope"]
            scope_room = math.inf if scope["max_spend_usd"] is None else float(scope["max_spend_usd"]) - per_scope.get(cand["scope_id"], 0.0)
            ad_room = math.inf if cand["ad_cap_usd"] is None else float(cand["ad_cap_usd"]) - allocated_by_pair.get((cand["ad_variant_id"], cand["scope_id"]), 0.0)
            shared_room = shared_left if (shared_left is not None and cand["ad_variant_id"] in shared_cap[0]) else math.inf
            if min(scope_room, ad_room, shared_room) > 0.01:
                stranded.append(f"{cand['ad_variant_id']}/{cand['scope_id']}")
        if stranded:
            checks.append(Check("D5", FAIL,
                                f"${num(unallocated)} left unallocated while passing placements still have room: {', '.join(stranded[:4])}"))
        else:
            checks.append(Check("D5", PASS, "unallocated budget has no passing placement with remaining room"))

    # R6 rationale (warning only)
    rationale = row.get("rationale") or ""
    warns = []
    if len(rationale.strip()) < 20:
        warns.append("rationale missing or very short")
    elif allocations and not any(a.get("ad_variant_id", "") in rationale for a in allocations):
        warns.append("rationale does not name any funded ad")
    checks.append(Check("R6", WARN if warns else PASS, "; ".join(warns) or "rationale present and names the funded ads"))

    if any(c.status == FAIL for c in checks):
        verdict = FAIL
    elif any(c.status == WARN for c in checks):
        verdict = WARN
    else:
        verdict = PASS
    return {"case_id": req["case_id"], "verdict": verdict, "checks": checks}


def evaluate(requests, rows_by_case, ev: Evidence):
    return [evaluate_case(req, rows_by_case.get(req["case_id"]), ev) for req in requests]


# --------------------------------------------------------------------------
# reports
# --------------------------------------------------------------------------

def verdict_reason(result) -> str:
    bad = [c for c in result["checks"] if c.status != PASS]
    if not bad:
        return "all checks pass"
    return " ".join(f"[{c.check_id} {c.status}] {c.detail}" for c in bad)


def write_evaluation_md(path: Path, requests, rows_by_case, ev: Evidence,
                        sample_summary: str | None, output_name: str):
    results = evaluate(requests, rows_by_case, ev)
    counts = Counter(r["verdict"] for r in results)
    fail_by_check = Counter()
    warn_by_check = Counter()
    for r in results:
        for c in r["checks"]:
            if c.status == FAIL:
                fail_by_check[c.check_id] += 1
            elif c.status == WARN:
                warn_by_check[c.check_id] += 1

    lines = [
        "# Evaluation -- HackerRank Orchestrate (December 2026)",
        "",
        f"Evaluator: `python3 code/evaluation/main.py` (independent recomputation from `dataset/` SQLite stores; "
        f"the agent's internals are not trusted). Evaluated file: `{output_name}` "
        f"against {len(requests)} requests.",
        "",
        "## Summary",
        "",
        f"- PASS: {counts.get(PASS, 0)}",
        f"- PASS_WITH_WARNINGS: {counts.get(WARN, 0)}",
        f"- FAIL: {counts.get(FAIL, 0)}",
        "",
        "Failures by check: " + (", ".join(f"{k} x{v}" for k, v in sorted(fail_by_check.items())) or "none") + ".",
        "Warnings by check: " + (", ".join(f"{k} x{v}" for k, v in sorted(warn_by_check.items())) or "none") + ".",
        "",
    ]
    if sample_summary:
        lines += ["## Sample calibration", "", sample_summary, ""]
    lines += [
        "## Method",
        "",
        "- **E1 Evidence coverage** -- decision metrics cover exactly the eligible campaign candidates for the case scopes at `as_of`.",
        "- **E2 Citations/cutoff** -- every evidence source exists; no report, ad limit or segment cited was reported/effective after `as_of`.",
        "- **R1/R2 Metric recomputation** -- primary and secondary values, statuses, operator/limit and `meets_limit` recomputed from delivery/outcome/secondary reports (latest at cutoff; projected values accepted for signed fixed blocks).",
        "- **R3 Analyzed comparisons** -- comparison and arm IDs match `ab_tests` deliveries among the case candidates, and every completed comparison with arms among the candidates at cutoff is reported.",
        "- **R4 Proposed tests** -- present when requested (including conditional follow-up tests gated on a settled-zero cohort), with arms/varied/held_fixed/decision_rule; both-arms cost plus any stated one-time fee, budget-left and fits_budget reconcile when the request states a price.",
        "- **R5 Creative** -- campaign ad, grounded element/change; cited video-segment timestamps lie inside the segment window.",
        "- **D1 Budget** -- allocations + unallocated reconcile to the request budget.",
        "- **D2 Caps** -- scope totals and per-ad amounts respect scope caps (NULL = no scope cap), the latest signed ad-limit caps at cutoff, and any shared cap over two ads stated in the request.",
        "- **D3 Eligibility/secondary** -- funded placements are eligible, primary-confirmed (or positive fixed-block projections), secondary-passing, and meet any minimum-outcomes rule in the request.",
        "- **D4 Objective consistency** -- allocations match an independent greedy/fixed-block recomputation for the request objective (skipped with a warning for bundle-style fixed options stated only in question text).",
        "- **D5 Leftover budget** -- unallocated money must have no passing placement with scope/ad/shared room remaining.",
        "- **R6 Rationale** -- present and names funded ads (warning only).",
        "",
        "Verdicts: PASS = every check passes; PASS_WITH_WARNINGS = no failures, at least one warning; "
        "FAIL = at least one check failed. The Reason column lists the relevant failed/warned checks with details.",
        "",
        "## Per-case verdicts",
        "",
        "| case_id | verdict | reason / relevant steps |",
        "|---|---|---|",
    ]
    for r in results:
        reason = verdict_reason(r).replace("|", "\\|")
        lines.append(f"| {r['case_id']} | {r['verdict']} | {reason} |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return results, counts


def write_usage_report(path: Path, *, num_requests: int, model_provider: str, model_name: str,
                       model_calls: int, input_tokens: int, output_tokens: int, total_cost_usd: float):
    total_tokens = input_tokens + output_tokens
    per_request = num_requests or 1
    lines = [
        "# Token Usage and Cost Analysis",
        "",
        "Full-dataset agent run that produced the submitted `output.csv` "
        f"({num_requests} requests). The agent in `code/main.py` is a deterministic, "
        "stdlib-only program with no LLM/API calls; this evaluator likewise makes no model calls. "
        "Usage of the separate coding assistant used during development is not part of this run and is not counted.",
        "",
        "| model provider | model name | model calls | input tokens | output tokens | total tokens | est. cost (USD) |",
        "|---|---|---:|---:|---:|---:|---:|",
        f"| {model_provider} | {model_name} | {model_calls} | {input_tokens} | {output_tokens} | {total_tokens} | {total_cost_usd:.2f} |",
        "",
        f"- Requests in run: {num_requests}",
        f"- Total model calls: {model_calls}",
        f"- Total tokens: {total_tokens} (input {input_tokens} + output {output_tokens})",
        f"- Average tokens per request: {total_tokens / per_request:.2f}",
        f"- Estimated total cost: ${total_cost_usd:.2f}",
        f"- Estimated cost per request: ${total_cost_usd / per_request:.2f}",
        "",
        "Per-model breakdown: the single row above is the complete breakdown -- no model was called. "
        "There is no nondeterminism from a model in this run; results are fully reproducible with "
        "`python3 code/main.py`. No API keys or credentials are used or stored.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def read_csv_rows(path: Path):
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main(argv=None) -> int:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Evaluate Orchestrate agent output")
    parser.add_argument("--requests", default=str(root / "dataset" / "marketing_requests.csv"))
    parser.add_argument("--output", default=str(root / "output.csv"))
    parser.add_argument("--dataset-dir", default=str(root / "dataset"))
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent),
                        help="directory for evaluation.md / usage_report.md (default: this file's directory)")
    parser.add_argument("--sample-requests", default=str(root / "dataset" / "sample_marketing_requests.csv"))
    parser.add_argument("--sample-output", default=str(root / "dataset" / "sample_output.csv"))
    parser.add_argument("--no-sample-calibration", action="store_true")
    parser.add_argument("--strict", action="store_true", help="exit non-zero if any scored case FAILs")
    parser.add_argument("--model-provider", default="none (deterministic agent)")
    parser.add_argument("--model-name", default="none")
    parser.add_argument("--model-calls", type=int, default=0)
    parser.add_argument("--input-tokens", type=int, default=0)
    parser.add_argument("--output-tokens", type=int, default=0)
    parser.add_argument("--total-cost-usd", type=float, default=0.0)
    args = parser.parse_args(argv)

    dataset_dir = Path(args.dataset_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ev = Evidence(dataset_dir)

    requests_path = Path(args.requests)
    if not requests_path.exists() and (dataset_dir / "marketing_requests.csv").exists():
        requests_path = dataset_dir / "marketing_requests.csv"
    requests = read_csv_rows(requests_path)
    rows_by_case = {r["case_id"]: r for r in read_csv_rows(Path(args.output))}

    sample_summary = None
    sample_req_path, sample_out_path = Path(args.sample_requests), Path(args.sample_output)
    if not args.no_sample_calibration and sample_req_path.exists() and sample_out_path.exists():
        sample_reqs = read_csv_rows(sample_req_path)
        sample_rows = {r["case_id"]: r for r in read_csv_rows(sample_out_path)}
        sample_results = evaluate(sample_reqs, sample_rows, ev)
        sc = Counter(r["verdict"] for r in sample_results)
        sample_summary = (
            f"Evaluator applied to the 37 worked sample plans in `dataset/sample_output.csv`: "
            f"PASS {sc.get(PASS, 0)}, PASS_WITH_WARNINGS {sc.get(WARN, 0)}, FAIL {sc.get(FAIL, 0)}. "
            "The worked plans are the reference for calibrating the checks above; any sample "
            "failure would indicate a checker/agent misunderstanding rather than a scored-run defect."
        )
        bad = [r for r in sample_results if r["verdict"] == FAIL]
        if bad:
            sample_summary += " Sample failures: " + "; ".join(
                f"{r['case_id']}: {verdict_reason(r)}" for r in bad[:10])

    results, counts = write_evaluation_md(
        out_dir / "evaluation.md", requests, rows_by_case, ev, sample_summary,
        output_name=Path(args.output).name,
    )
    write_usage_report(
        out_dir / "usage_report.md", num_requests=len(requests),
        model_provider=args.model_provider, model_name=args.model_name,
        model_calls=args.model_calls, input_tokens=args.input_tokens,
        output_tokens=args.output_tokens, total_cost_usd=args.total_cost_usd,
    )
    print(f"Evaluated {len(requests)} cases from {args.output}: "
          f"PASS {counts.get(PASS, 0)}, PASS_WITH_WARNINGS {counts.get(WARN, 0)}, FAIL {counts.get(FAIL, 0)}")
    print(f"Wrote {out_dir / 'evaluation.md'} and {out_dir / 'usage_report.md'}")
    if args.strict and counts.get(FAIL, 0):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
