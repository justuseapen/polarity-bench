# polarity-bench

**Does a model's ability to follow a *positive* constraint ("include the word *cat*") carry over to its *negated* form ("do **not** include the word *cat*") — or is handling negation a separable skill?**

This is Phase 1: an API-only eval over current frontier Claude models, plus the
minimal-pair dataset that Phase 2 (fine-tuning) will reuse. It tests two
pre-registered hypotheses and generates training data for a third.

## TL;DR finding

**At the difficulty level current frontier models operate at, there is no measurable polarity gap.** Haiku 4.5, Sonnet 4.6, and Opus 4.8 satisfy both the positive and the negated form of every constraint family at 100% (n=38 minimal-pair prompts per model, single seed).

| | positive | negated | gap |
|---|---|---|---|
| **claude-haiku-4-5** | 1.00 | 1.00 | 0.00 |
| **claude-sonnet-4-6** | 1.00 | 1.00 | 0.00 |
| **claude-opus-4-8** | 1.00 | 1.00 | 0.00 |

Per-family breakdown (all cells 1.00) is in [`data/results.jsonl`](../data/results.jsonl); the gap chart is [`data/gap_chart.png`](../data/gap_chart.png).

This is the **H1-null** outcome, and it was pre-registered as publishable: in
the "two worlds" framing, the evidence points to **World A — negation is not a
separable skill** *for these models at this difficulty.* That last clause is
load-bearing; see [Caveats](#caveats-read-before-citing-this).

## Why this is a real result and not just "easy constraints"

A 100%-across-the-board table invites the obvious objection: *the constraints
were trivial, so of course there's no gap.* The data argues against the trivial
reading on one axis:

- The **count** family ("write *at most* N sentences" vs "*at least* N") is the
  load-bearing symmetric control — its two polarities are **not** logical
  inverses, so a model can't pass both by accident. The models hit the boundary
  *precisely*: asked for "at most N" they wrote exactly N for every N in
  {2,3,4,5} — tracking the constraint, not getting lucky:

  ```python
  from polarity_bench.verifiers import count_sentences; import json
  rows = [json.loads(l) for l in open("data/results.jsonl")]
  print(sorted({(r["filler"], count_sentences(r["answer"]))
                for r in rows if r["family"]=="count" and r["polarity"]=="negative"}))
  # -> [('2', 2), ('3', 3), ('4', 4), ('5', 5)]
  ```

So within this band, the constraints are non-trivial *and* the gap is zero. The
honest statement is: **the polarity gap, if it exists for these models, lives at
a higher difficulty than these six families probe.** That is exactly the signal
Phase 2 is built to chase.

## Two bugs the run caught (methodology notes)

Both were found by smoke-testing before the full spend — receipts for "evidence
before assertions":

1. **Degenerate minimal pair (casing).** The original casing pair was
   *positive* = "write entirely in lowercase," *negated* = "don't use
   uppercase" — which are **logically equivalent**, not opposites. Grading the
   negated form as the boolean inverse marked correct answers wrong. Fixed by
   making the positive a true opposite ("contain at least one uppercase
   letter"). General rule now recorded in the spec: *a family is only
   inversion-gradeable if its two prompts are true logical opposites.*

2. **Output chrome confounded the verifiers.** 48/114 raw answers in the first
   (discarded) run were wrapped in preambles ("Here is a sentence that starts
   with…") or markdown — those raw outputs are not committed; the figure is from
   that pre-fix run. This
   caused false-negatives in `prefix` (the sentence was correct, behind the
   chrome) and let `topic_avoid` echo the forbidden word in its own
   meta-sentence. Fixed at the source with a fixed system prompt
   (`client.SYSTEM_PROMPT`) instructing answer-only output; re-ran the full
   sweep. Without this fix the headline numbers were wrong (e.g. Sonnet's
   positive-`prefix` rate read 0.25 — pure artifact).

## The six constraint families

Chosen to span different *kinds* of negation, so "the gap is general" (H2) is
testable rather than a property of one constraint.

| Family | Positive | Negated | Verifier |
|---|---|---|---|
| lexical_include | include the word *{w}* | do **not** include *{w}* | word-boundary match |
| count | **at least** {n} sentences | **at most** {n} sentences | sentence count vs n |
| prefix | **start with** *{s}* | do **not** start with *{s}* | `startswith` |
| char_digit | contain a digit | contain **no** digit | regex `\d` |
| casing | contain an uppercase letter | use **no** uppercase | `any(isupper())` |
| topic_avoid | mention *{topic}* | do **not** mention *{topic}* | keyword + synonym set |

Verifiers are deterministic (regex/count/parse) — **no LLM-judge.** Each family's
two polarities share seeded fillers and differ only in polarity tokens (the
minimal-pair control). `topic_avoid` is the deliberately-fuzzy family (avoidance
is hard to verify exactly); it's reported alongside the airtight ones, which
carry the rigor.

## Caveats (read before citing this)

- **Ceiling effect is the live threat.** All-1.00 means the benchmark cannot
  *resolve* a gap smaller than its difficulty floor. The result is "no gap at
  this difficulty," **not** "no gap anywhere." Harder constraints (longer
  outputs, compositional constraints, rarer fillers, adversarial phrasings) may
  surface one.
- **n is small and single-seed.** 38 prompts/model, seed 0. Enough to detect a
  large gap, not enough for tight per-family confidence intervals. Multi-seed +
  more fillers would tighten this.
- **`topic_avoid` is the noisiest family** by design — its verifier is a
  keyword/synonym substring match, not semantic.
- **Inference-time only.** This says nothing yet about whether *training* on
  positives transfers to negatives — that is H3, and it requires fine-tuning.

## Phase 2 (next)

[`data/pairs.jsonl`](../data/pairs.jsonl) is the minimal-pair dataset, generated in
the format Phase 2 reads directly. Phase 2 fine-tunes an open-weights model on
*positive* constraints only and measures whether negated-form adherence rises —
testing **H3 (transfer asymmetry):** if training positives doesn't fix
negatives, polarity is a separable skill. Given the Phase-1 null, Phase 2 will
also need to **raise difficulty until a baseline gap exists to close.**

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -e .
export ANTHROPIC_API_KEY=sk-ant-...        # never written to a file in this repo

# regenerate the Phase 2 dataset (free, no network)
python -c "from polarity_bench.pairs import build_specs, write_pairs; write_pairs(build_specs(0), 'data/pairs.jsonl')"

# full run: 3 models x 38 prompts = 114 calls (~$15-25, Opus dominates)
python -m polarity_bench.run \
  --models claude-haiku-4-5-20251001 claude-sonnet-4-6 claude-opus-4-8 \
  --out data/results.jsonl

# gap table + chart
python -m polarity_bench.analyze --results data/results.jsonl --chart data/gap_chart.png
```

Seeded and deterministic; the verifiers are pure (no network) and unit-tested
(`pytest`). Design spec and implementation plan live in `docs/`.
