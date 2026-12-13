# Solution — HackerRank Orchestrate (December 2026): “Are the Campaigns Working?”

Deterministic, stdlib-only Python agent + evaluator. No network access, no
LLM/model calls, no API keys, no randomness: the same inputs always produce
the same `output.csv`.

## Setup

- Python 3.10+ (standard library only; there are no dependencies to install
  and no environment variables or secrets are used).

## Reproduce `output.csv`

From the challenge repository root (with the kickoff `dataset/` in place):

```bash
python3 code/main.py
```

This reads `dataset/marketing_requests.csv` and the SQLite evidence stores
in `dataset/` and writes `output.csv` at the repository root (one plan per
scored request, 500 rows). Useful flags: `--requests`, `--dataset-dir`,
`--output` (see `python3 code/main.py --help`).

From an extracted copy of `code.zip` (files at the archive root), the same
run is:

```bash
python3 main.py --dataset-dir <path-to-dataset> --output <path-to-output.csv>
```

## Run the evaluator

```bash
python3 code/evaluation/main.py            # writes evaluation/evaluation.md + evaluation/usage_report.md
python3 code/evaluation/main.py --strict   # also exits non-zero if any case FAILs
```

The evaluator independently recomputes the evidence from `dataset/` (it
does not import the agent) and writes one verdict per scored case. It also
calibrates itself against the 37 worked sample plans in
`dataset/sample_output.csv` (result reported at the top of
`evaluation/evaluation.md`).

## How the agent works

1. **Evidence retrieval** — for each request, candidates are deliveries in
   *eligible* case scopes (`case_scopes.eligible == 1`) for *campaign* ads
   (`ads.ad_source == 'campaign'`) of the request's campaign. Peer ads are
   never funded. Qualifying outcomes are the latest `outcome_reports` for
   the request's `success_event` reported on or before `as_of` (signed
   reconciliations replace provisional snapshots; a null count is pending).
   The secondary metric is the latest `secondary_reports` row for the
   request's metric at the cutoff; a null numerator is *pending* and such
   candidates are not funded.
2. **Caps** — scope cap (`case_scopes.max_spend_usd`; NULL on an eligible
   scope means *no* scope cap), the latest `ad_limits` cap effective and
   reported at the cutoff, and any shared cap over two ads stated in the
   request text.
3. **Allocation** — greedy by objective (lowest cost-per-outcome; highest
   net value per historical spend dollar, with unit values from the request,
   per-ad signed terms in the question, or signed ad-limit terms; or most
   confirmed outcomes) up to budget/scope/ad/shared room. Signed
   fixed-block requests (full-budget alternatives / indivisible blocks) are
   projected as `floor(price × historical outcomes / historical spend)`
   (net projects contribution minus the request's per-order incentive) and
   at most one positive block is booked. Unsupported spend stays
   unallocated.
4. **Comparisons** — every completed A/B test whose arms are among the
   candidates at the cutoff is reported as `analyzed`, with arm spend,
   qualifying outcomes, cost per outcome and secondary results, plus an
   isolation note (a single element is credited only when the test changed
   just that element). A `proposed` comparison (with per-arm price plus any
   stated one-time fee checked against the post-rollout balance) and a
   matching creative recommendation are emitted when the request asks for
   a test/edit, including conditional follow-ups gated on a settled-zero
   cohort. Video-segment timestamps are selected from
   `video_segment_metrics` by CTA clicks per playback at segment start.

Per-case decision traces (allocations, metrics and cited evidence source
IDs from the scored run) are in `traces/scored_traces.jsonl`.

## Evaluator

`evaluation/main.py` checks, per case: evidence coverage and citation
cutoff discipline (E1–E2), primary/secondary metric recomputation (R1–R2),
analyzed-comparison coverage and arm fidelity (R3), proposed-test design
and cost reconciliation (R4), creative grounding including video-segment
timestamp bounds (R5), rationale presence (R6), and budget reconciliation,
caps (including shared caps), eligibility/secondary/minimum-outcomes, and
objective consistency against an independent allocation recomputation
(D1–D5). See `evaluation/evaluation.md` for the method and per-case verdicts.

## Token usage and cost

The agent and evaluator are deterministic programs that make **no model
calls**: 0 calls, 0 input/output tokens, $0.00 estimated cost for the
500-request run (see `evaluation/usage_report.md`). There is therefore no
model/provider nondeterminism affecting reproducibility.

## Known limitations

- Bundle-style fixed options stated only in question text (two cases) are
  allocated greedily and flagged with a warning by the evaluator rather
  than combinatorially optimised.
- Creative scene descriptions are grounded in segment metrics, ad copy and
  CTA text; the videos/images themselves are not semantically interpreted.
