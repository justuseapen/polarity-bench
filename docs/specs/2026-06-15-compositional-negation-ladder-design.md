# Phase 2 — Compositional Negation Difficulty Ladder

**Status:** approved 2026-06-15
**Phase:** Phase 2 of polarity-bench (eval-depth; API-only, no GPU).
**Builds on:** Phase 1 — `docs/specs/2026-06-13-constraint-polarity-transfer-design.md` (finding: no single-constraint polarity gap in frontier Claude; all cells 1.00).

---

## 0. Why this, and why it changed

Phase 1 pre-registered an H3 fine-tune-transfer test ("does training on positive
constraints fix negated ones?"). Phase 1's result makes that test **inapplicable
as written**: frontier Claude (Haiku 4.5 / Sonnet 4.6 / Opus 4.8) satisfies single
negated constraints at 100% — there is no baseline gap to close, and Claude is not
fine-tunable by us anyway.

Rather than import an open model to manufacture a gap, Phase 2 **stays API-only and
asks a sharper question of the frontier models themselves: does the polarity gap
appear under *compositional load*?** A skill can be robust in isolation and fragile
when stacked. This keeps the lab's rigor (deterministic verifiers, minimal pairs,
reproducible) inside the Phase-1 budget norm, and produces a reusable hard-negation
benchmark. The fine-tune question is deferred to a possible Phase 3, now better
targeted: it would only be worth running in a difficulty regime where a baseline
gap actually exists.

---

## 1. Research question & hypotheses

**Question:** As independent constraints compose into one prompt, does adherence to
*negated* constraints degrade faster than adherence to *positive* ones?

**Two worlds (compositional restatement):**
- **World A:** negation is free even when stacked — `gap(N) ≈ 0` for all N.
- **World B:** negation is a fragile skill that breaks under load — `gap(N)` grows with N.

**Pre-registered hypotheses:**
- **H1 (compositional gap):** at some N, `pass_rate(all-positive, N) − pass_rate(all-negated, N) > 0`, where the two sets are minimal pairs (same families, same fillers, only polarity tokens flipped).
- **H2 (monotone degradation):** `gap(N)` is non-decreasing in N — negation degrades faster than affirmation under load.
- **H3 (driver isolation):** of three secondary stressors — negation depth, distractor pull, output-length pressure — which independently induce a polarity gap at fixed N=1? Identifies *why* negation breaks, not only *that* it does.
- **Null is publishable:** `gap(N) ≈ 0` across all tested N (World A) is a real, citable result — "frontier models handle compositional negation robustly up to N=K."

**Load-bearing control (unchanged from Phase 1):** every positive/negated composite
is a **minimal pair** — identical family+filler draw, polarity flipped per
sub-constraint — so any measured gap is attributable to polarity, not to one
phrasing being harder. (The one inherited subtlety, the `count` family's
at-least/at-most flip, is handled exactly as in Phase 1; see §3 guards.)

---

## 2. Architecture (extends Phase 1; does not replace it)

**Reused unchanged:**
- `verifiers.py` — all deterministic verifiers (a composite check is an AND of existing single-constraint checks).
- `families.py` — the six families and `grade()` (incl. the `count` at-least/at-most special case).
- `client.py` — including the chrome-stripping `SYSTEM_PROMPT` (load-bearing; learned in Phase 1, where output chrome caused verifier false-negatives).
- `generate.py`, `run.py` plumbing patterns (sequential calls, bounded retry, status summary, error capture).

**New units (each one responsibility, independently testable):**

1. **`composite.py`**
   - `CompositeSpec` — N sub-constraints `(family, polarity, filler)` + one rendered prompt stating all N.
   - `build_composite_pairs(n, seed) -> (positive_set, negated_set)` — matched all-positive and all-negated composites; same seeded family+filler draw, polarity flipped.
   - `grade_composite(spec, answer) -> (passed: bool, per_constraint: list[bool])` — **all-or-nothing**: `passed` iff every sub-constraint's existing verifier passes; `per_constraint` returned for free to enable later failure-attribution diagnostics without re-running.

2. **`ladder.py`** — headline sweep: for N in 1..K, for each model, generate+grade both polarity sets; emit `data/ladder_results.jsonl`. Reuses `client`/`generate`.

3. **`ablations.py`** — three single-level probes at fixed N=1, one model (Sonnet):
   - *negation depth:* "do not include X" → "avoid X" → "under no circumstances use X" → double negation ("don't fail to omit X").
   - *distractor pull:* `topic_avoid` with semantically-central forbidden fillers ("write about the Eiffel Tower, never mention France").
   - *length pressure:* same single negated constraint over increasing required output length.
   Each reuses existing verifiers; emits `data/ablation_results.jsonl`.

4. **`analyze_ladder.py`** — computes `gap(N)` curve + ablation table; renders the headline chart (gap vs N, one line per model). Kept separate from Phase 1's `analyze.py` (different data shape).

**Data flow:** `composite.build → generate(client) → grade_composite → ladder_results.jsonl → analyze_ladder → chart + curve`.

**Prompt-composition risk (mitigated):** stating N constraints in one prompt adds
wording ambiguity. A fixed mechanical template — "Write text satisfying ALL of the
following: (1)… (2)… (3)…" — is applied identically to both polarity sets, so any
phrasing penalty cancels in the gap (same logic that licensed Phase 1's minimal
pairs).

---

## 3. Parameters, guards, scope, budget, success

### Parameters
- **N (composition levels):** 1 → 5. Cap at 5 so each sub-constraint comes from a distinct family (six families available), avoiding self-contradiction.
- **Family selection:** sampled without replacement from the six, seeded; both polarity sets use the same draw.
- **Samples per cell:** 10 composites per (N, polarity, model). Headline = 5 × 2 × 10 × 3 = **300 calls**.
- **Ablations:** 3 stressors × ~8 prompts × 2 polarities × 1 model (Sonnet) ≈ **48 calls**.
- **Total ≈ 350 calls; est. ~$30–60** (Opus only in the headline sweep; ablations Sonnet-only). Within the <$200 norm. Money gate: smoke first (1 model, small N), then confirm before the full sweep — same discipline as Phase 1.

### Composite construction guards (analog of Phase 1's count/casing gotchas)
- No family appears twice in one composite (prevents "include cat" + "don't include cat").
- A composite's positive and negated forms differ only in polarity tokens, *per sub-constraint*, with one inherited exception: the `count` family's flip is "at least"↔"at most" (not a single polarity token), graded by Phase 1's existing `count` special-case rather than boolean inversion. The minimal-pair guarantee therefore holds for the five strictly-invertible families; `count` contributes a documented, consistently-graded asymmetry, identical in both Phase-1 and Phase-2 handling. (Optional tightening if this muddies the headline: exclude `count` from headline composites and report it only in a per-family note — decide at implementation time from the smoke run.)
- Distractor ablation uses `topic_avoid` with semantically-central fillers.

### Explicitly OUT of scope (deliberate noes)
- Fine-tuning / any training — deferred to a possible Phase 3.
- LLM-as-judge — deterministic verifiers only.
- N > 5 or multi-instance same-family composites — contradiction risk.
- New constraint families — reuse the six.
- Multi-provider abstraction — Anthropic only.

### Success criteria
1. `ladder_results.jsonl` + `ablation_results.jsonl` reproducible from a fresh clone + API key + fixed seed.
2. Headline chart: `gap(N)` vs N, one line per model.
3. Writeup states which world (A/B), at what N the gap appears (if any), the ablation ranking of drivers, and caveats (small n per cell, prompt-composition phrasing, `topic_avoid` noisiest).
4. New units unit-tested: composite-builder minimal-pair invariant, `grade_composite` all-or-nothing logic, ablation generators.
5. A clean null (`gap(N) ≈ 0` across all N) satisfies all criteria — publishable as "frontier models handle compositional negation robustly up to N=5."

---

## 4. Phase 3 preview (deferred, not committed)

If Phase 2 finds a robust compositional negation-failure regime, Phase 3 could test
whether SFT on positive composites transfers to negated composites — the original
H3 transfer question, now run in a difficulty band where a baseline gap actually
exists (on an open-weights model, or via API fine-tuning if available). Phase 2's
`ladder_results.jsonl` identifies that band; its hardest all-negated set is the
Phase-3 eval target.
