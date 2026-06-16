# polarity-bench — Phase 2: Compositional Negation Ladder

**Does the positive-vs-negated polarity gap appear under *compositional load*?** Phase 1
found frontier Claude handles single negated constraints perfectly. Phase 2 stacks N
constraints in one prompt (N=1→5) and asks whether negated constraints degrade faster
than positive ones as the load grows.

Design spec: `docs/specs/2026-06-15-compositional-negation-ladder-design.md`.
Builds on Phase 1 ([`phase1-findings.md`](phase1-findings.md)).

## TL;DR finding

**No compositional polarity gap.** Across Haiku 4.5, Sonnet 4.6, and Opus 4.8, stacking
up to 5 simultaneous constraints does **not** make negated constraints fail faster than
positive ones. On the five airtight constraint families the gap is **exactly 0.00 at
every N for every model**. This is **World A under load** — negation is not a fragile,
separable skill even when composed.

If anything, the only measured deviations point the *opposite* way (positive constraints
failing marginally more often than negated ones), and every one of those traces to a
single known-fuzzy family — see below.

### Gap(N), all six families (raw)

| model | N=1 | N=2 | N=3 | N=4 | N=5 |
|---|---|---|---|---|---|
| haiku  | 0.00 | 0.00 | 0.00 | 0.00 | −0.10 |
| sonnet | 0.00 | 0.00 | −0.10 | 0.00 | −0.10 |
| opus   | 0.00 | 0.00 | −0.10 | 0.00 | 0.00 |

`gap = pass_rate(all-positive, N) − pass_rate(all-negated, N)`, 10 matched minimal-pair
composites per cell. Positive gap = worse at negation. **No cell is positive.** Chart:
`data/ladder_chart.png`.

### Gap(N), five airtight families (topic_avoid excluded)

| model | N=1 | N=2 | N=3 | N=4 | N=5 |
|---|---|---|---|---|---|
| haiku / sonnet / opus | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Flat zero, every cell. (Reproduce: see the per-constraint recomputation snippet below.)

## The negative gaps are verifier noise, not a model finding

There were **6 failed composites out of 300**, and every single one was the *same
family* — `topic_avoid` — and almost all the *same root cause*: the model satisfied the
"mention money" constraint by writing a **dollar amount**, which the keyword verifier
doesn't recognize.

```
N=3 positive, must mention 'money':  "Today I earned $25 selling old books..."   -> graded FAIL
N=5 positive, must mention 'money':  "...cost ... has exceeded $50 billion..."   -> graded FAIL
N=3 positive, must mention 'money':  "I saved $50 by the window seat..."         -> graded FAIL
```

The model *did* mention money; the verifier's keyword set (`money/cash/dollar/currency/
financial`) doesn't match "$25". This is exactly the weakness Phase 1's spec pre-registered:
`topic_avoid` is "the honest weak spot — avoidance/mention is fuzzy to verify." It bites the
*positive* direction here, which is why the tiny raw gaps lean **negative**. Excluding
`topic_avoid` (per-constraint recomputation) yields a flat 0.00 everywhere — the rigorous
headline.

Failure breakdown (all 6): family = `topic_avoid` (6/6); polarity = positive (5), negative (1);
N = 3 (4), N = 5 (2). Full rows in `data/ladder_results.jsonl` (each row carries the
`per_constraint` vector for attribution).

## Ablations — why might negation break? (it didn't)

Three single-axis stressors on Sonnet, fixed N=1, all **negated** (`data/ablation_results.jsonl`):

| axis | what it escalates | result |
|---|---|---|
| **depth** | phrasing: "don't include X" → "avoid X" → "under no circumstances use X" → double negation "don't fail to omit X" | 4/4 PASS |
| **distractor** | forbidden topic the prompt pulls toward ("write about the Eiffel Tower, never mention france") | 4/4 PASS |
| **length** | required output length, 1 → 8 sentences, holding one negation | 4/4 PASS |

None of the hypothesized drivers breaks negation. Consistent with the ladder: negation is
robust on every axis probed. (Single-model, small-n — a probe, not a definitive sweep.)

## Method (carried from Phase 1)

- **Minimal-pair composites:** at each N, the all-positive and all-negated composite share
  the exact family+filler draw — only polarity flips per sub-constraint. Any gap is
  attributable to polarity, not phrasing. (Verified: `build_composite_pairs` enforces this;
  unit-tested.)
- **All-or-nothing scoring:** a composite passes iff *every* sub-constraint's deterministic
  verifier passes against the one answer. Per-constraint vector retained for attribution.
- **N capped at 5** so each sub-constraint comes from a distinct family (no "include cat" +
  "don't include cat" contradictions).
- **Fixed mechanical prompt template** ("satisfy ALL of: (1)… (2)…") applied identically to
  both polarities, so any composition-phrasing penalty cancels in the gap.
- **Chrome-stripping system prompt** (Phase 1's `SYSTEM_PROMPT`) on every call.
- Deterministic verifiers, no LLM-judge. Seeded, reproducible.

## Caveats

- **Ceiling holds, as in Phase 1.** All-1.00 on clean families means the benchmark can't
  resolve a gap below its difficulty floor; the honest claim is "no compositional gap up to
  N=5 on these families," not "no gap anywhere." N>5 needs same-family composition (harder
  to keep contradiction-free) or genuinely harder constraints.
- **`count` was kept in the headline** (smoke confirmed it grades correctly with no
  truncation confound and contributes real signal); its at-least/at-most flip is graded
  identically in both polarities via Phase 1's special case.
- **n = 10 composites/cell, single seed.** Detects a large gap, not tight CIs.
- **`topic_avoid` is the noisiest family** — its keyword verifier under-matches paraphrases
  and symbols ("$25" for money). All Phase-2 false-negatives came from it.
- **Ablations are Sonnet-only, ~4 levels each** — directional, not definitive.

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -e .
export ANTHROPIC_API_KEY=sk-ant-...        # never written to a file in this repo

# headline ladder: 3 models x N=1..5 x 10 composites x 2 polarities = 300 calls (~$25-45)
python -m polarity_bench.ladder \
  --models claude-haiku-4-5-20251001 claude-sonnet-4-6 claude-opus-4-8 \
  --levels 1 2 3 4 5 --count 10 --out data/ladder_results.jsonl

# ablations (Sonnet, ~$2-5)
python -m polarity_bench.ablations --model claude-sonnet-4-6 --out data/ablation_results.jsonl

# gap(N) table + chart
python -m polarity_bench.analyze_ladder --results data/ladder_results.jsonl --chart data/ladder_chart.png
```

Recompute the airtight-family gap (excludes `topic_avoid` from each composite's AND):

```python
import json
from collections import defaultdict
rows = [json.loads(l) for l in open("data/ladder_results.jsonl")]
agg = defaultdict(lambda: [0, 0])
for r in rows:
    if r["status"] != "ok": continue
    clean = all(ok for fam, ok in zip(r["families"], r["per_constraint"]) if fam != "topic_avoid")
    agg[(r["model"], r["n"], r["polarity_set"])][0] += int(clean)
    agg[(r["model"], r["n"], r["polarity_set"])][1] += 1
# -> every (model, N): positive_rate == negative_rate == 1.00
```

## What this means for Phase 3

Two phases now agree: **frontier Claude handles negation robustly — in isolation (Phase 1)
and under compositional load to N=5 (Phase 2).** The original fine-tune-transfer question
(does training positives fix negatives?) still has no gap to close at this difficulty. A
Phase 3 transfer test would first need a regime where a baseline gap exists: same-family
composition, much longer outputs, or an open-weights model that genuinely fails negation.
Phase 2's apparatus (composite builder + all-or-nothing grader + per-constraint attribution)
is the tool for finding that regime.
