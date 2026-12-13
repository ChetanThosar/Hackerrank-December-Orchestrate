#!/usr/bin/env python3
"""HackerRank Orchestrate (Dec 2026) -- "Are the Campaigns Working?" agent.

Starter implementation (stdlib only, deterministic, no network / no LLM calls).

Run from the repository root:

    python3 code/main.py

Reads ``dataset/marketing_requests.csv`` plus the SQLite evidence stores in
``dataset/`` and writes one campaign plan per scored request to
``output.csv`` at the repository root (columns per problem_statement.md ->
Required Output / dataset/output_json.md).

Core logic (reverse-engineered from, and validated against, the 37 worked
sample plans in ``dataset/sample_output.csv``):

* Candidates are deliveries in *eligible* case scopes
  (``case_scopes.eligible == 1``) for *campaign* ads of the request's
  campaign.  Peer ads / other campaigns are never funded.
* Qualifying outcomes come from ``outcome_reports`` for the request's
  ``success_event`` reported on or before ``as_of``; when a delivery has
  several reports (provisional snapshot, then a signed reconciliation)
  the latest report at the cutoff wins.  A null count is still pending.
* The secondary metric comes from ``secondary_reports`` for the request's
  ``secondary_metric`` reported on or before ``as_of`` (latest wins).
  Rate = 100 * numerator / denominator.  A null numerator is *pending*:
  the value is ``null`` and ``meets_limit`` is ``null``.  Candidates whose
  secondary result is pending or fails the limit are not funded.
* Spend caps: the scope cap (``case_scopes.max_spend_usd``; NULL on an
  eligible scope means *no* scope-level cap, not $0) and the ad cap
  (latest ``ad_limits`` row for (scope, ad) effective *and* reported on or
  before ``as_of`` -- later revisions/provisional quotes do not apply),
  plus any shared cap over two ads stated in the request text (latest
  amount effective at the cutoff).
* Ranking by objective: lowest cost-per-outcome, highest net value per
  historical spend dollar, or most confirmed outcomes.  Fund greedily in
  that order up to budget / scope room / ad cap; anything unsupported
  stays unallocated.
* Signed fixed-block variants (question says full-budget alternatives /
  at most one complete block / no partial blocks): the reservation price
  is the signed ad-limit amount, projected outcomes are
  ``floor(price * historical_outcomes / historical_spend)`` and, for
  ``net_value``, projected net subtracts the per-order incentive stated in
  the request from the contribution parsed out of the signed ad-limit
  reason.  At most one block is booked, only if it beats the alternative
  (and, for net value, is positive).

Completed A/B tests whose deliveries are among the case candidates are
reported as ``analyzed`` comparisons; a ``proposed`` comparison (and a
matching creative recommendation) is emitted only when the request
actually asks for a test/edit.  Multimodal creative inspection (watching
video / reading images) and the two-market bundle optimisation in the
question text (e.g. case_293 style) are left as documented TODOs -- video
segment timestamps are still selected from ``video_segment_metrics``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def num(value):
    """Round to 2dp; return int when the result is whole (matches samples)."""
    if value is None:
        return None
    rounded = round(float(value), 2)
    return int(rounded) if rounded == int(rounded) else rounded


def dumps(rows) -> str:
    return json.dumps(rows, separators=(",", ":"), ensure_ascii=False)


def load_table(dataset_dir: Path, db_name: str, table: str) -> list[dict]:
    path = dataset_dir / db_name
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute(f"SELECT * FROM {table}")]
    finally:
        con.close()


def latest_at_cutoff(rows, date_field, as_of):
    """Latest row (by date_field) reported/effective on or before as_of."""
    eligible = [r for r in rows if r.get(date_field) and r[date_field] <= as_of]
    if not eligible:
        return None
    return max(eligible, key=lambda r: (r[date_field], str(r.get("report_id") or r.get("limit_id") or "")))


# --------------------------------------------------------------------------
# question-text parsing (signed terms that live only in the request text
# or in an ad-limit `reason`)
# --------------------------------------------------------------------------

def parse_question_unit_values(question: str, as_of: str) -> dict[str, float]:
    """Per-ad contribution terms stated in the question, e.g.
    'signed contribution terms published and effective on 2026-12-15 are
    $22 per qualifying unit for ad_09 and $25 for ad_11.'
    Returns {} when the effective date is after the cutoff.
    """
    m = re.search(r"effective on (\d{4}-\d{2}-\d{2})[^.]*?(?:are|is)\s+(.*?)(?:\.|$)", question)
    if not m:
        return {}
    effective, clause = m.group(1), m.group(2)
    if effective > as_of:
        return {}
    values = {}
    for amount, ad in re.findall(r"\$([\d.]+)(?:\s+per qualifying \w+)?\s+for\s+(ad_\d+)", clause):
        values[ad] = float(amount)
    return values


def parse_limit_contribution(reason: str):
    if not reason:
        return None
    m = re.search(r"[Cc]ontribution is \$([\d.]+) per qualifying", reason)
    return float(m.group(1)) if m else None


def parse_per_arm_price(question: str):
    for pat in (
        r"\$([\d.]+)[^.]{0,40}?\bper (?:proposed test |test )?arm\b",
        r"\$([\d.]+)[^.]{0,40}?\bfor each arm\b",
        r"\bper-arm[^.]{0,40}?\$([\d.]+)",
    ):
        m = re.search(pat, question, flags=re.I)
        if m:
            return float(m.group(1))
    return None


FIXED_BLOCK_PHRASES = (
    "full-budget alternatives",
    "at most one complete block",
    "no partial blocks",
)

PROPOSE_RE = re.compile(
    r"(propose|draft a controlled test|specify a follow-up|opening-shot test|"
    r"opening edit|testable sentence|sketch[^.]*test|design[^.]*test)",
    re.I,
)


def parse_one_time_fee(question: str) -> float:
    m = re.search(r"one-time \$([\d.]+)[^.]{0,20}?fee", question, re.I)
    return float(m.group(1)) if m else 0.0


def parse_shared_cap(question: str, as_of: str):
    """Shared cap over two ads stated in the request text (latest amount
    effective on or before as_of).  Returns (ads, cap) or None."""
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


def conditional_test_ad(question: str):
    """Ad named by a conditional follow-up template, or None:
    'Recommend a follow-up creative test for ad_X only if ... count of zero.'"""
    m = re.search(r"recommend a follow-up creative test for (ad_\d+) only if[^.]*count of zero", question, re.I)
    return m.group(1) if m else None


def wants_proposed_test(question: str, cands) -> bool:
    q = question.lower()
    if "give a clean comparison if needed" in q:
        return False
    named_ad = conditional_test_ad(question)
    if named_ad:
        named = [c for c in cands if c["ad_variant_id"] == named_ad]
        return bool(named) and all(not c["outcome_pending"] and c["qualifying_outcomes"] == 0 for c in named)
    if PROPOSE_RE.search(question):
        return True
    if re.search(r"\b(recommend|design|specify|draft|describe)\b[^.]{0,60}\b(test|a/b|comparison|experiment)\b", question, re.I):
        return True
    return bool(re.search(r"\bwhat a/b test would\b|\bhow would you test\b", question, re.I))


def fmt_ts(ms: int) -> str:
    """Milliseconds -> mm:ss[.frac] with trailing zeros trimmed (7800 -> 00:07.8)."""
    minutes, rem = divmod(int(ms), 60_000)
    seconds, frac_ms = divmod(rem, 1000)
    text = f"{minutes:02d}:{seconds:02d}"
    if frac_ms:
        text += "." + f"{frac_ms:03d}".rstrip("0")
    return text


# --------------------------------------------------------------------------
# agent
# --------------------------------------------------------------------------

class Agent:
    def __init__(self, dataset_dir: Path):
        self.ads = {r["ad_id"]: r for r in load_table(dataset_dir, "ads.sqlite", "ads")}

        self.scopes_by_case = defaultdict(list)
        for r in load_table(dataset_dir, "case_scopes.sqlite", "case_scopes"):
            if r["case_id"]:
                self.scopes_by_case[r["case_id"]].append(r)

        self.deliveries_by_scope = defaultdict(list)
        for r in load_table(dataset_dir, "delivery_report.sqlite", "delivery_report"):
            self.deliveries_by_scope[r["scope_id"]].append(r)

        self.outcomes_by_delivery = defaultdict(list)
        for r in load_table(dataset_dir, "outcome_reports.sqlite", "outcome_reports"):
            self.outcomes_by_delivery[r["delivery_id"]].append(r)

        self.secondary_by_delivery = defaultdict(list)
        for r in load_table(dataset_dir, "secondary_reports.sqlite", "secondary_reports"):
            self.secondary_by_delivery[r["delivery_id"]].append(r)

        self.limits_by_pair = defaultdict(list)
        for r in load_table(dataset_dir, "ad_limits.sqlite", "ad_limits"):
            self.limits_by_pair[(r["scope_id"], r["ad_id"])].append(r)

        self.ab_by_delivery = defaultdict(list)
        self.ab_by_comparison = defaultdict(list)
        for r in load_table(dataset_dir, "ab_tests.sqlite", "ab_tests"):
            self.ab_by_delivery[r["delivery_id"]].append(r)
            self.ab_by_comparison[r["comparison_id"]].append(r)

        self.segments_by_delivery = defaultdict(list)
        for r in load_table(dataset_dir, "video_segment_metrics.sqlite", "video_segment_metrics"):
            self.segments_by_delivery[r["delivery_id"]].append(r)

    # -- evidence retrieval -------------------------------------------------

    def ad_limit(self, scope_id, ad_id, as_of):
        rows = [
            r for r in self.limits_by_pair.get((scope_id, ad_id), [])
            if r["effective_on"] <= as_of and r["reported_on"] <= as_of
        ]
        if not rows:
            return None
        return max(rows, key=lambda r: (r["effective_on"], r["reported_on"], r["limit_id"]))

    def outcome_at_cutoff(self, delivery_id, event, as_of):
        rows = [
            r for r in self.outcomes_by_delivery.get(delivery_id, [])
            if r["event"] == event and r["reported_on"] <= as_of
        ]
        if not rows:
            return None
        return max(rows, key=lambda r: (r["reported_on"], r["report_id"]))

    def secondary_at_cutoff(self, delivery_id, metric, as_of):
        rows = [
            r for r in self.secondary_by_delivery.get(delivery_id, [])
            if r["metric"] == metric and r["reported_on"] <= as_of
        ]
        if not rows:
            return None
        return max(rows, key=lambda r: (r["reported_on"], r["report_id"]))

    def candidates(self, req) -> list[dict]:
        """One pooled candidate per (ad, eligible scope)."""
        as_of = req["as_of"]
        pooled: dict[tuple[str, str], dict] = {}
        for scope in self.scopes_by_case[req["case_id"]]:
            if scope["eligible"] != 1:
                continue
            for delivery in self.deliveries_by_scope.get(scope["scope_id"], []):
                ad = self.ads.get(delivery["ad_id"])
                if not ad or ad["campaign_id"] != req["campaign_id"] or ad["ad_source"] != "campaign":
                    continue
                outcome = self.outcome_at_cutoff(delivery["delivery_id"], req["success_event"], as_of)
                if outcome is None:
                    continue
                secondary = self.secondary_at_cutoff(delivery["delivery_id"], req["secondary_metric"], as_of)
                key = (delivery["ad_id"], scope["scope_id"])
                cand = pooled.setdefault(key, {
                    "ad_variant_id": delivery["ad_id"],
                    "scope_id": scope["scope_id"],
                    "scope": scope,
                    "delivery_ids": [],
                    "spend_usd": 0.0,
                    "qualifying_outcomes": 0,
                    "outcome_reports": [],
                    "secondary_reports": [],
                    "outcome_pending": False,
                })
                cand["delivery_ids"].append(delivery["delivery_id"])
                cand["spend_usd"] += float(delivery["spend_usd"] or 0)
                cand["outcome_reports"].append(outcome)
                if outcome["count"] is None:
                    cand["outcome_pending"] = True
                else:
                    cand["qualifying_outcomes"] += int(outcome["count"])
                if secondary is not None:
                    cand["secondary_reports"].append(secondary)

        question_values = parse_question_unit_values(req["question"], as_of)
        incentive = float(req["incentive_cost_usd"]) if req["incentive_cost_usd"] else 0.0

        for cand in pooled.values():
            cand["spend_usd"] = round(cand["spend_usd"], 2)
            cand["ad_limit"] = self.ad_limit(cand["scope_id"], cand["ad_variant_id"], as_of)
            cand["ad_cap_usd"] = cand["ad_limit"]["max_spend_usd"] if cand["ad_limit"] else None
            self._score_secondary(cand, req)
            self._score_primary(cand, req, question_values, incentive)
        return sorted(pooled.values(), key=lambda c: (c["scope_id"], c["ad_variant_id"]))

    def _score_secondary(self, cand, req):
        limit = float(req["secondary_limit_pct"]) if req["secondary_limit_pct"] else None
        cand["secondary"] = {
            "name": req["secondary_metric"],
            "value": None,
            "unit": "percent",
            "status": "unavailable",
            "operator": req["secondary_operator"],
            "limit": num(limit) if limit is not None else None,
            "meets_limit": None,
        }
        reports = cand["secondary_reports"]
        if not reports:
            return
        if any(r["numerator"] is None for r in reports):
            cand["secondary"]["status"] = "pending"
            return
        numerator = sum(r["numerator"] for r in reports)
        denominator = sum(r["denominator"] or 0 for r in reports)
        cand["secondary_numerator"] = numerator
        cand["secondary_denominator"] = denominator
        if not denominator:
            return
        value = round(100.0 * numerator / denominator, 2)
        cand["secondary"]["value"] = value
        cand["secondary"]["status"] = "confirmed"
        cand["secondary"]["numerator"] = numerator
        cand["secondary"]["denominator"] = denominator
        if limit is not None:
            cand["secondary"]["meets_limit"] = (
                value <= limit if req["secondary_operator"] == "<=" else value >= limit
            )

    def _unit_value(self, cand, req, question_values):
        if req["outcome_value_usd"]:
            return float(req["outcome_value_usd"])
        if cand["ad_variant_id"] in question_values:
            return question_values[cand["ad_variant_id"]]
        if cand["ad_limit"]:
            contrib = parse_limit_contribution(cand["ad_limit"]["reason"])
            if contrib is not None:
                return contrib
        return None

    def _score_primary(self, cand, req, question_values, incentive):
        objective = req["objective"]
        count = cand["qualifying_outcomes"]
        spend = cand["spend_usd"]
        unit_for = {"cost_per_outcome": "USD", "net_value": "USD", "max_confirmed_outcomes": "count"}
        cand["unit_value"] = self._unit_value(cand, req, question_values) if objective == "net_value" else None
        cand["primary"] = {
            "name": objective,
            "value": None,
            "unit": unit_for.get(objective, "USD"),
            "status": "unavailable",
        }
        if cand["outcome_pending"] and not cand["outcome_reports"][-1]["count"]:
            cand["primary"]["status"] = "pending"
            return
        if cand["outcome_pending"]:
            # a pooled delivery is still pending; a confirmed value cannot be
            # established for the pooled candidate at the cutoff
            cand["primary"]["status"] = "pending"
            return
        cand["primary"]["status"] = "confirmed"
        if objective == "cost_per_outcome":
            cand["primary"]["value"] = num(spend / count) if count else None
            if not count:
                cand["primary"]["status"] = "unavailable"
        elif objective == "net_value":
            if cand["unit_value"] is None:
                cand["primary"]["status"] = "unavailable"
            else:
                cand["primary"]["value"] = num(count * (cand["unit_value"] - incentive) - spend)
        else:  # max_confirmed_outcomes
            cand["primary"]["value"] = count

    # -- allocation ---------------------------------------------------------

    def allocate(self, req, cands):
        budget = float(req["budget_usd"] or 0)
        question = req["question"].lower()
        fixed_block = any(p in question for p in FIXED_BLOCK_PHRASES)
        passing = [
            c for c in cands
            if c["primary"]["status"] == "confirmed"
            and c["primary"]["value"] is not None
            and c["secondary"]["meets_limit"] is True
        ]
        if fixed_block:
            return self._allocate_fixed_block(req, passing, budget)
        return self._allocate_greedy(req, passing, budget)

    def _allocate_greedy(self, req, passing, budget):
        if req["objective"] == "cost_per_outcome":
            ranked = sorted(passing, key=lambda c: (c["primary"]["value"], c["ad_variant_id"], c["scope_id"]))
        elif req["objective"] == "net_value":
            ranked = sorted(
                passing,
                key=lambda c: (-(c["primary"]["value"] / c["spend_usd"]) if c["spend_usd"] else 0,
                               c["ad_variant_id"], c["scope_id"]),
            )
        else:
            ranked = sorted(
                passing,
                key=lambda c: (-c["qualifying_outcomes"],
                               c["spend_usd"] / c["qualifying_outcomes"] if c["qualifying_outcomes"] else math.inf,
                               c["ad_variant_id"], c["scope_id"]),
            )
        # An eligible scope with max_spend_usd NULL has no scope-level cap
        # (bounded only by budget and any ad cap) -- it is NOT $0.
        scope_room = {
            s["scope_id"]: (float(s["max_spend_usd"]) if s["max_spend_usd"] is not None else math.inf)
            for s in self.scopes_by_case[req["case_id"]] if s["eligible"] == 1
        }
        shared = parse_shared_cap(req["question"], req["as_of"])
        shared_left = shared[1] if shared else None
        allocations, remaining = [], budget
        for cand in ranked:
            if remaining <= 0:
                break
            amount = min(remaining, scope_room.get(cand["scope_id"], 0.0))
            if cand["ad_cap_usd"] is not None:
                amount = min(amount, float(cand["ad_cap_usd"]))
            if shared_left is not None and cand["ad_variant_id"] in shared[0]:
                amount = min(amount, shared_left)
            if amount > 0:
                allocations.append({
                    "ad_variant_id": cand["ad_variant_id"],
                    "scope": {"scope_id": cand["scope_id"]},
                    "allocation_usd": num(amount),
                })
                scope_room[cand["scope_id"]] -= amount
                remaining -= amount
                if shared_left is not None and cand["ad_variant_id"] in shared[0]:
                    shared_left -= amount
        return allocations, remaining

    def _allocate_fixed_block(self, req, passing, budget):
        """Signed indivisible reservations: book at most one full block."""
        incentive = float(req["incentive_cost_usd"]) if req["incentive_cost_usd"] else 0.0
        best, best_key = None, None
        for cand in passing:
            price = cand["ad_cap_usd"]
            scope_cap = cand["scope"]["max_spend_usd"]
            if price is None or price > budget or (scope_cap is not None and price > scope_cap):
                continue
            if not cand["spend_usd"]:
                continue
            projected = math.floor(price * cand["qualifying_outcomes"] / cand["spend_usd"])
            cand["projected_outcomes"] = projected
            cand["reservation_usd"] = price
            if req["objective"] == "net_value":
                if cand["unit_value"] is None:
                    continue
                projected_net = projected * (cand["unit_value"] - incentive) - price
                cand["projected_net_value"] = round(projected_net, 2)
                if projected_net <= 0:
                    continue
                key = (projected_net, -price)
            else:
                key = (projected, -price)
            if best_key is None or key > best_key or (key == best_key and
                    (cand["ad_variant_id"], cand["scope_id"]) < (best["ad_variant_id"], best["scope_id"])):
                best, best_key = cand, key
        if best is None:
            return [], budget
        allocations = [{
            "ad_variant_id": best["ad_variant_id"],
            "scope": {"scope_id": best["scope_id"]},
            "allocation_usd": num(best["reservation_usd"]),
        }]
        return allocations, budget - float(best["reservation_usd"])

    # -- comparisons / creative --------------------------------------------

    def completed_comparisons(self, req, cands):
        # Report every completed comparison whose arms are among this case's
        # candidates at the cutoff, whether or not the question wording
        # mentions a test (e.g. "credits a single creative edit -- what can
        # we claim?").  Sample plans report exactly the two such overlaps.
        as_of = req["as_of"]
        by_delivery = {d: c for c in cands for d in c["delivery_ids"]}
        comparisons = []
        touched = {}
        for cand in cands:
            for delivery_id in cand["delivery_ids"]:
                for row in self.ab_by_delivery.get(delivery_id, []):
                    if row["reported_on"] <= as_of:
                        touched.setdefault(row["comparison_id"], []).append(row)
        for comparison_id in sorted(touched):
            rows = touched[comparison_id]
            arms = sorted({r["arm_id"] for r in rows})
            if len(arms) < 2:
                continue
            finding_parts, varied, held_fixed = [], [], []
            for arm in arms:
                arm_rows = [r for r in rows if r["arm_id"] == arm]
                arm_cands = [by_delivery[r["delivery_id"]] for r in arm_rows if r["delivery_id"] in by_delivery]
                if not arm_cands:
                    continue
                spend = sum(c["spend_usd"] for c in arm_cands)
                count = sum(c["qualifying_outcomes"] for c in arm_cands)
                sec = arm_cands[0]["secondary"]
                finding_parts.append(
                    f"{arm} ({', '.join(sorted({c['ad_variant_id'] for c in arm_cands}))}): "
                    f"spend ${num(spend)}, {count} qualifying outcomes"
                    + (f", ${num(spend / count)} per outcome" if count else "")
                    + (f", secondary {sec['value']}% (meets limit: {sec['meets_limit']})"
                       if sec["value"] is not None else f", secondary {sec['status']}")
                )
                for r in arm_rows:
                    if r["changed_element"] and r["changed_element"] not in varied:
                        varied.append(r["changed_element"][:220])
                    if r["held_fixed"] and r["held_fixed"] not in held_fixed:
                        held_fixed.append(r["held_fixed"][:220])
            # Isolation note: credit a single element only when the completed
            # comparison actually changed just that element.
            change_signals = []
            for arm in arms[1:]:
                for r in rows:
                    if r["arm_id"] != arm:
                        continue
                    text = r["changed_element"] or ""
                    text = text.split("Arm B contains the change.", 1)[-1]
                    for sentence in re.split(r"(?<=[.!?])\s+", text):
                        if re.search(r"\b(added|changed|switched|language|attachment|opening line|cta)\b", sentence, re.I):
                            cleaned = sentence.strip()
                            if cleaned and cleaned not in change_signals:
                                change_signals.append(cleaned[:160])
            finding = "; ".join(finding_parts) + "."
            if len(change_signals) >= 2:
                finding += (" Several elements changed together, so this compares the full ads "
                            "and does not isolate a single edit.")
            elif len(change_signals) == 1:
                finding += f" The only recorded change was: {change_signals[0]}"
            comparisons.append({
                "status": "analyzed",
                "comparison_id": comparison_id,
                "arms": arms,
                "varied": varied[:2],
                "held_fixed": held_fixed[:1],
                "finding": finding,
            })
        return comparisons

    def best_video_segment(self, cand, as_of):
        best = None
        for delivery_id in cand["delivery_ids"]:
            for seg in self.segments_by_delivery.get(delivery_id, []):
                if seg["reported_on"] > as_of or not seg["playbacks_at_start"]:
                    continue
                rate = seg["cta_clicks"] / seg["playbacks_at_start"]
                if best is None or rate > best[0]:
                    best = (rate, seg)
        return best[1] if best else None

    def proposed_test(self, req, allocations, cands, unallocated):
        if not wants_proposed_test(req["question"], cands):
            return None, None
        funded_ids = {a["ad_variant_id"] for a in allocations}
        named_ad = conditional_test_ad(req["question"])
        if named_ad:
            pool = [c for c in cands if c["ad_variant_id"] == named_ad]
        else:
            pool = [c for c in cands if c["ad_variant_id"] in funded_ids] or \
                   [c for c in cands if c["secondary"]["meets_limit"] is True] or cands
        if not pool:
            return None, None
        cand = sorted(pool, key=lambda c: (c["ad_variant_id"], c["scope_id"]))[0]
        ad = self.ads[cand["ad_variant_id"]]
        segment = self.best_video_segment(cand, req["as_of"])
        question = req["question"].lower()

        if segment is not None and ("opening" in question or "video" in question or "timestamp" in question):
            element = "video opening"
            reference = f"{fmt_ts(segment['segment_start_ms'])}–{fmt_ts(segment['segment_end_ms'])}"
            creative_change = (
                f"Open with the segment at {reference} "
                f"({segment['cta_clicks']} CTA clicks from {segment['playbacks_at_start']} starts)."
            )
            varied = ["opening shot"]
        elif "cta" in question or "call to action" in question:
            element, varied = "call to action", ["call to action"]
            reference, creative_change = ad.get("cta"), "Test the proposed call-to-action wording."
        elif "headline" in question:
            element, varied = "headline", ["headline"]
            reference, creative_change = (ad.get("ad_copy") or "")[:160], "Test the proposed headline."
        else:
            element, varied = "primary copy", ["primary copy"]
            reference, creative_change = (ad.get("ad_copy") or "")[:160], "Test the proposed primary-copy variation."

        creative = {
            "ad_variant_id": cand["ad_variant_id"],
            "element": element,
            "proposed_change": creative_change,
            "reference": reference,
        }
        if segment is not None:
            creative["source_id"] = segment["segment_report_id"]

        primary_phrase = {
            "cost_per_outcome": "cost per qualifying outcome",
            "net_value": "net value",
            "max_confirmed_outcomes": "confirmed qualifying outcomes",
        }.get(req["objective"], "cost per qualifying outcome")
        direction = ">=" if req["secondary_operator"] == ">=" else "at or below"
        comparison = {
            "status": "proposed",
            "comparison_id": None,
            "arms": [f"Current {cand['ad_variant_id']}", f"{cand['ad_variant_id']} with proposed {element}"],
            "varied": varied,
            "held_fixed": ["audience", "placement", "offer", "spend per arm"],
            "decision_rule": (
                f"Switch if the proposed {element} improves {primary_phrase} and "
                f"{req['secondary_metric']} stays {direction} {num(float(req['secondary_limit_pct']))}% "
                f"after both arms settle."
            ),
        }
        per_arm = parse_per_arm_price(req["question"])
        if per_arm is not None:
            estimated = round(2 * per_arm + parse_one_time_fee(req["question"]), 2)
            comparison["estimated_cost_usd"] = num(estimated)
            comparison["available_for_test_usd"] = num(unallocated)
            comparison["fits_budget"] = estimated <= unallocated
        return creative, comparison

    # -- output assembly -----------------------------------------------------

    def decision_metrics(self, req, cands):
        metrics = []
        fixed_block = any(p in req["question"].lower() for p in FIXED_BLOCK_PHRASES)
        for cand in cands:
            entry = {
                "ad_variant_id": cand["ad_variant_id"],
                "scope": {"scope_id": cand["scope_id"]},
                "spend_usd": num(cand["spend_usd"]),
                "qualifying_outcomes": cand["qualifying_outcomes"],
                "primary": dict(cand["primary"]),
                "secondary": dict(cand["secondary"]),
            }
            if fixed_block and "projected_outcomes" in cand:
                entry["primary"] = {
                    "name": req["objective"],
                    "value": num(cand.get("projected_net_value", cand["projected_outcomes"])),
                    "unit": cand["primary"]["unit"],
                    "status": "projected",
                }
                entry["projected_qualifying_outcomes"] = cand["projected_outcomes"]
                entry["reservation_usd"] = num(cand["reservation_usd"])
            metrics.append(entry)
        return metrics

    def evidence_refs(self, req, cands, allocations, comparisons, creative):
        refs = [{
            "source_id": req["case_id"],
            "detail": (
                f"{req['objective']} for {req['success_event']}; "
                f"budget ${num(float(req['budget_usd']))}, evidence cutoff {req['as_of']}."
            ),
        }]
        for scope in sorted(self.scopes_by_case[req["case_id"]], key=lambda s: s["scope_id"]):
            if scope["eligible"] == 1:
                detail = f"Eligible placement in {scope['region']}. Spend cap ${num(scope['max_spend_usd'])}."
            else:
                detail = f"Ineligible placement in {scope['region']} ({scope['country']}); not funded."
            refs.append({"source_id": scope["scope_id"], "detail": detail})

        for cand in cands:
            region = cand["scope"]["region"]
            for outcome in cand["outcome_reports"]:
                detail = f"{region} qualifying outcome report for {cand['ad_variant_id']}"
                if outcome["count"] is not None:
                    detail += f": {outcome['count']} outcomes"
                if outcome.get("measurement_definition"):
                    detail += f" ({outcome['measurement_definition']})"
                refs.append({"source_id": outcome["report_id"], "detail": detail})
            for secondary in cand["secondary_reports"]:
                if secondary["numerator"] is None:
                    detail = f"{secondary['metric']} is pending"
                    if secondary["settles_on"]:
                        detail += f". Expected {secondary['settles_on']}."
                else:
                    detail = (
                        f"{secondary['metric']} was {secondary['numerator']} of "
                        f"{secondary['denominator']} over {secondary['window_days']} days."
                    )
                refs.append({"source_id": secondary["report_id"], "detail": detail})
            if cand["ad_limit"]:
                refs.append({
                    "source_id": cand["ad_limit"]["limit_id"],
                    "detail": f"Ad cap ${num(cand['ad_limit']['max_spend_usd'])}: {cand['ad_limit']['reason'][:180]}",
                })

        funded = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in allocations}
        for cand in cands:
            if (cand["ad_variant_id"], cand["scope_id"]) in funded:
                ad = self.ads[cand["ad_variant_id"]]
                refs.append({
                    "source_id": cand["ad_variant_id"],
                    "detail": f"Client ad copy: {(ad.get('ad_copy') or '')[:140]} CTA: {ad.get('cta')}",
                })
        for comparison in comparisons:
            if comparison["status"] == "analyzed":
                refs.append({"source_id": comparison["comparison_id"],
                             "detail": comparison["finding"][:240]})
        if creative and creative.get("source_id"):
            refs.append({"source_id": creative["source_id"],
                         "detail": f"Video segment supporting the proposed opening at {creative.get('reference')}."})
        return refs

    def rationale(self, req, cands, allocations, unallocated):
        by_key = {(c["ad_variant_id"], c["scope_id"]): c for c in cands}
        if not allocations:
            return (
                "No placement is funded: no eligible candidate has both a confirmed primary result "
                f"and a {req['secondary_metric']} result meeting the "
                f"{req['secondary_operator']} {num(float(req['secondary_limit_pct']))}% limit at the "
                f"{req['as_of']} cutoff. The full ${num(float(req['budget_usd']))} stays unallocated "
                "until that evidence settles."
            )
        parts = []
        for alloc in allocations:
            cand = by_key[(alloc["ad_variant_id"], alloc["scope"]["scope_id"])]
            parts.append(
                f"Fund {alloc['ad_variant_id']} in {cand['scope']['region']} "
                f"(${num(alloc['allocation_usd'])}, {cand['primary']['name']} "
                f"{cand['primary']['value']}, secondary {cand['secondary']['value']}% within the "
                f"{req['secondary_operator']} {num(float(req['secondary_limit_pct']))}% limit)"
            )
        pending = [c for c in cands if c["secondary"]["status"] == "pending"
                   and c["primary"]["status"] == "confirmed"]
        if pending:
            cheapest = min(pending, key=lambda c: c["primary"]["value"] if isinstance(c["primary"]["value"], (int, float)) else math.inf)
            parts.append(
                f"{cheapest['ad_variant_id']} in {cheapest['scope']['region']} was not funded because "
                f"its {req['secondary_metric']} result is still pending at cutoff"
            )
        text = "; ".join(parts) + "."
        if unallocated:
            text += (
                f" ${num(unallocated)} remains unallocated because eligible scope/ad caps are exhausted "
                "or no further candidate clears both the primary evidence and the secondary limit."
            )
        return text

    def plan(self, req) -> dict:
        cands = self.candidates(req)
        allocations, remaining = self.allocate(req, cands)
        unallocated = num(round(remaining, 2))

        comparisons = self.completed_comparisons(req, cands)
        creative, proposed = self.proposed_test(req, allocations, cands, remaining)
        if proposed is not None:
            comparisons.append(proposed)
        creative_list = [creative] if creative else []

        return {
            "case_id": req["case_id"],
            "allocations_json": dumps(allocations),
            "unallocated_budget_usd": unallocated,
            "decision_metrics_json": dumps(self.decision_metrics(req, cands)),
            "creative_recommendations_json": dumps(creative_list),
            "comparisons_json": dumps(comparisons),
            "evidence_refs_json": dumps(self.evidence_refs(req, cands, allocations, comparisons, creative)),
            "rationale": self.rationale(req, cands, allocations, remaining),
        }


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------

HEADER = [
    "case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
    "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale",
]


def main(argv=None) -> int:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Orchestrate Dec 2026 campaign-plan agent")
    parser.add_argument("--requests", default=str(root / "dataset" / "marketing_requests.csv"))
    parser.add_argument("--dataset-dir", default=str(root / "dataset"))
    parser.add_argument("--output", default=str(root / "output.csv"))
    args = parser.parse_args(argv)

    requests_path = Path(args.requests)
    dataset_dir = Path(args.dataset_dir)
    output_path = Path(args.output)
    # Extracted code.zip layout (main.py at the archive root): fall back to
    # the requests file inside the supplied dataset directory.
    if not requests_path.exists() and (dataset_dir / "marketing_requests.csv").exists():
        requests_path = dataset_dir / "marketing_requests.csv"

    agent = Agent(dataset_dir)
    with requests_path.open(newline="", encoding="utf-8") as fh:
        requests = list(csv.DictReader(fh))

    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=HEADER)
        writer.writeheader()
        for req in requests:
            writer.writerow(agent.plan(req))
    print(f"Wrote {len(requests)} plans to {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
