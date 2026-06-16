# polarity-bench

**Is following a *negated* instruction ("do **not** include the word *cat*") a separate skill from following its *positive* twin ("include the word *cat*") — or does one come free with the other?**

polarity-bench is a small, rigorous, fully-reproducible eval that answers this for
current frontier models. It uses **minimal pairs** (positive and negated prompts that
differ *only* in polarity) and **deterministic verifiers** (regex / count / parse — no
LLM-as-judge), so every number has objective ground truth and a clone reproduces it.

## Headline finding

**Frontier Claude handles negation as well as affirmation — in isolation and under
compositional load.** Two phases, two pre-registered nulls, same answer:

| Phase | Question | Result |
|---|---|---|
| **[Phase 1](docs/phase1-findings.md)** | single constraints, 6 families × 2 polarities | gap **0.00** — no polarity gap |
| **[Phase 2](docs/phase2-findings.md)** | stack N=1→5 constraints per prompt | gap **0.00** at every N — no compositional gap |

Across Haiku 4.5, Sonnet 4.6, and Opus 4.8, positive and negated constraints are
satisfied at the same (ceiling) rate. In the "two worlds" framing this is **World A:
negation is not a separable skill** — at the difficulty current models operate at.

![positive vs negated adherence, both at ceiling](data/pass_rate_chart.png)

Both phases pre-registered the null as a valid, publishable outcome. The value is the
*method and the rigor*, not a flashy gap: this is what a clean negative result looks
like when you build the controls to trust it.

## Why trust the null (the part most evals skip)

A table of all-1.00 invites the obvious objection — *the constraints were trivial.*
Three things guard against that:

- **Minimal-pair control.** Positive and negated prompts share family, fillers, and
  verifier; only polarity tokens differ. Any gap would be attributable to polarity, not
  phrasing.
- **Non-trivial constraints, proven.** The `count` family asks for "at most N
  sentences"; models hit the boundary *exactly* (N, not fewer) — they're tracking the
  constraint, not getting lucky.
- **Every anomaly was chased to ground.** Smoke runs caught real bugs before the
  headline spend (a logically-degenerate constraint pair; output "chrome" that fooled a
  verifier). In Phase 2, all 6/300 failures traced to one deliberately-fuzzy family's
  keyword verifier, not to model behavior — documented, not hidden.

Honest caveats (ceiling effect, small per-cell n, the noisy `topic_avoid` family) are
spelled out in each phase's findings doc.

## Repo tour

```
src/polarity_bench/
  verifiers.py      deterministic ground-truth checks (pure, no network)
  families.py       6 constraint families + grade() (handles polarity + count special case)
  pairs.py          seeded single-constraint builder
  composite.py      Phase 2: N-constraint minimal-pair composites + all-or-nothing grader
  client.py         Anthropic wrapper + chrome-stripping system prompt
  generate.py       the only network unit
  run.py            Phase 1 driver
  ladder.py         Phase 2 driver (gap vs N)
  ablations.py      Phase 2 negation stressors (depth / distractor / length)
  analyze.py        Phase 1 gap table + charts
  analyze_ladder.py Phase 2 gap(N) curve + chart
data/               committed raw results, charts, and the pairs dataset
docs/
  phase1-findings.md, phase2-findings.md     the writeups
  specs/            pre-registered designs (hypotheses fixed before runs)
tests/              32 tests; verifiers are pure so the suite needs no API key
```

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -e .
.venv/bin/python -m pytest                 # 32 tests, no API key needed

export ANTHROPIC_API_KEY=sk-ant-...        # never written to a file in this repo

# Phase 1: 3 models × 6 families × 2 polarities (~$15-25)
.venv/bin/python -m polarity_bench.run \
  --models claude-haiku-4-5-20251001 claude-sonnet-4-6 claude-opus-4-8
.venv/bin/python -m polarity_bench.analyze

# Phase 2: compositional ladder, N=1..5 (~$25-45) + ablations
.venv/bin/python -m polarity_bench.ladder \
  --models claude-haiku-4-5-20251001 claude-sonnet-4-6 claude-opus-4-8 --levels 1 2 3 4 5 --count 10
.venv/bin/python -m polarity_bench.ablations --model claude-sonnet-4-6
.venv/bin/python -m polarity_bench.analyze_ladder
```

Seeded throughout; verifiers are pure and unit-tested.

## What's next

Both phases agree negation is robust at this difficulty, so a fine-tune *transfer* test
has no baseline gap to close yet. A future phase would first find a regime where a gap
exists — same-family composition, much longer outputs, or an open-weights model that
genuinely fails negation — then test whether training positives fixes negatives. The
Phase 2 apparatus (composite builder + all-or-nothing grader + per-constraint
attribution) is the tool for finding that regime.

## License

[Apache-2.0](LICENSE). Copyright 2026 Justus Eapen.
