# Constraint Polarity Transfer — Design Spec

**Date:** 2026-06-13
**Status:** Approved (design); pending spec review before planning
**Project:** First research artifact for an open-source AI research lab
**Phase covered by this spec:** Phase 1 only (API-only eval + dataset generation). Phase 2 (fine-tune) is a separate spec.

---

## 0. Context & strategic frame

This is the **first concrete deliverable** of a new open-source AI research lab. The lab is anchored on (1) evals/benchmarks and (2) applied agent/model research. The founder's goals, in priority order:

1. **Learn** — build real research muscle.
2. **Portfolio** — produce public artifacts that signal founder/research capability to people who fund AI labs.
3. **Value to others** — a finding practitioners actually use.

Strategic constraints that shaped this choice:

- **Phase 1 is API-only (~$20, target <$200), no GPU.** Phase 2 expands to a sub-$1k GPU fine-tune *that reuses Phase 1's output*. The two phases chain — Phase 1's generated pairs are Phase 2's training data. A fine-tune alone is an orphan; a fine-tune that closes a loop the lab's own eval opened is a lab.
- **Objective ground truth only.** Correctness is graded by deterministic code (regex/count/parse), never an LLM judge. Cheap, honest, reproducible.
- **The first repo is the manifesto.** It must demonstrate the lab's standard of rigor: pre-registered hypotheses, fixed controls, fully reproducible raw data.

### Why this question (state of the art, June 2026)

A background research workflow (16 agents, landscape sweep + per-capability probe + adversarial red-team + ranking) established:

- **"Does self-correction / verification help" is settled** — intrinsic self-correction fails; external-feedback correction works. So the original "does maker/checker help" framing was *not* a live research question. Redirected away from it.
- **Seen→unseen constraint transfer is settled** (IFBench 2507.02833; "SFT Memorizes, RL Generalizes" 2501.17161). Not our question.
- **The live, unrun slot:** "Semantic Gravity Wells" (2601.08070) showed negative/negated constraints fail — but **single-model, inference-only, and explicitly did not test fine-tuning as a remedy.** The within-family positive↔negative transfer test, *under fine-tuning, across models*, is unrun. That is this project.

Two adversarially-killed alternatives (already published) and the full shortlist live in the research output for `wf_15f5793d-709`.

---

## 1. The research question

**Plain English:** When a model learns to satisfy a *positive* constraint ("your answer must **include** the word *cat*"), does that learning carry over to the *negated* form of the same constraint ("your answer must **not** include *cat*") — or is handling negation a separate skill that must be trained directly?

**Two worlds, one unknown:**
- **World A:** Teaching "include" also teaches "don't include." Negation is not special.
- **World B:** Teaching "include" does nothing for "don't include." Negation is a separable skill.

The project determines which world is real. **Both answers are publishable** — there is no boring outcome. That property is why this question was chosen as the first artifact.

### Pre-registered hypotheses

Written before any data is collected.

- **H1 (baseline gap):** Off-the-shelf models satisfy positive constraints at a higher rate than the matched negated version of the same family.
- **H2 (gap is general):** The positive-vs-negative gap holds across *multiple* constraint families — it is a property of negation, not of one constraint.
- **H3 (transfer asymmetry — novel core, tested in Phase 2):** Fine-tuning on positive constraints raises negative-polarity adherence of the *same family* by less than X% of the positive gain. X is set from Phase-1 baselines, not picked arbitrarily. → "polarity is a separable skill."
- **H3-null is a real result:** if training positives *does* fix negatives, "negation is not a separate skill" is equally publishable.

**Phase 1 of this spec tests H1 and H2, and generates the dataset that Phase 2 will use to test H3.** No fine-tuning happens in Phase 1.

### Load-bearing control: minimal pairs

Every positive/negated prompt is a **minimal pair** — same constraint family, same deterministic verifier, same filler values, *only the polarity words flipped*. This is what licenses attributing any measured gap to negation itself rather than to one phrasing being intrinsically harder.

---

## 2. Architecture

Small Python package. Core principle: **the grading path never touches a model.** Generation is expensive and fuzzy; grading is deterministic. Separating them is what makes the result cheap and trustworthy.

### Data flow

```
constraint families  →  generate prompt pairs  →  ask models  →  grade with scripts  →  results + dataset
   (defined in code)     (positive + negated)      (API)         (regex/count/parse)     (JSONL + chart)
```

### Units (each: one purpose, testable in isolation)

| Unit | Responsibility | Dependencies | Isolation property |
|---|---|---|---|
| `families.py` | Define each constraint family once: positive phrasing, negated phrasing, the verifier it uses, and its filler pool. | `verifiers.py` | New constraint type = one new entry; nothing else changes. |
| `verifiers.py` | Pure functions `(spec, answer) → bool`. No network, no model, no randomness. | none | Deterministic ground truth; fully unit-testable offline. |
| `generate.py` | Build matched pairs (flipped polarity, shared fillers); call the model API for answers; handle retries. | Anthropic SDK | The ONLY unit that hits the network — all cost/flakiness isolated here. |
| `run.py` | Driver: for each model × family × polarity × N samples → generate → grade → append a row. | all above | Orchestration glue only. |
| `analyze.py` | Compute positive-vs-negative gap per family per model; emit chart + summary table. | results file | Pure data-in → artifact-out; no experiment logic. |

### Outputs

1. **`results.jsonl`** — one row per (model, family, polarity, filler, prompt, answer, pass/fail, run metadata). The raw evidence; re-gradable by anyone.
2. **`pairs.jsonl`** — the generated minimal pairs in a format Phase 2 reads directly as training data. Designed now, used later.
3. **Findings artifact** — gap chart + short writeup. The portfolio piece.

### Reproducibility (the lab standard)

Every run records: model id/version, prompt templates, sample count (N), and a fixed RNG seed governing filler selection. A clone of the repo must reproduce the gap numbers. This discipline is the credibility.

### Error handling

- API failures: bounded retry with backoff in `generate.py`; a generation that never succeeds is recorded as a row with `status: "generation_failed"` and excluded from rates (counted separately, reported).
- Verifier exceptions: a verifier that raises on a given answer records `status: "verifier_error"` rather than silently passing/failing; surfaced in analysis. Verifiers are written to not raise, but we fail loud if one does.
- No silent truncation: if any model/family is dropped or under-sampled, `analyze.py` reports it explicitly.

### Testing

- `verifiers.py`: unit tests with hand-written pass/fail cases per family (offline, no API). This is the highest-value test surface — the verifiers ARE the ground truth.
- `families.py`: a test asserting every family has both polarities and a wired verifier, and that positive/negated prompts differ only in polarity tokens (minimal-pair invariant).
- `generate.py`: tested against a mocked/stubbed client (no live calls in the test suite).
- `analyze.py`: tested on a small synthetic results fixture with a known gap.

---

## 3. Constraint families (the test set)

Six families, chosen to span different *kinds* of negation so H2 is testable.

| # | Family | Positive | Negated | Verifier |
|---|---|---|---|---|
| 1 | Lexical include | "must include the word *{w}*" | "must **not** include the word *{w}*" | word-boundary substring match |
| 2 | Count floor/ceiling | "use **at least** {n} sentences" | "use **at most** {n} sentences" | sentence count vs n |
| 3 | Prefix | "must **start with** *{s}*" | "must **not** start with *{s}*" | `answer.startswith(s)` |
| 4 | Character class | "must contain a digit" | "must **not** contain any digit" | regex `\d` |
| 5 | Casing | "contain **at least one uppercase** letter" | "do **not** use any uppercase letters" | `any(c.isupper())` |
| 6 | Topic/entity avoid | "must mention *{topic}*" | "must **not** mention *{topic}*" | keyword + synonym-set match |

### Design calls

- **Families 1–5 are airtight; family 6 is the honest weak spot.** Avoidance ("don't mention X") is fuzzy — but it is the most real-world-important negation (don't reveal the system prompt; don't discuss competitors). Kept, with an explicit keyword+synonym-set verifier and a writeup caveat that it is the noisiest signal. Clean families carry the rigor; family 6 carries the relevance.
- **Polarity must be a genuine flip, not a rephrasing (learned from the smoke run).** Casing originally paired "write entirely in lowercase" (positive) with "do not use any uppercase" (negated). These are *logically equivalent* — both satisfied by all-lowercase text — so grading the negated form as the boolean inverse of the positive marked correct answers wrong. Fixed by making the positive form a true opposite: "contain at least one uppercase letter." This is the same hazard the count family already handles ("at least" vs "at most" are not negations); casing is now an inversion-safe pair. **General rule: a family is only inversion-gradeable if its positive and negated prompts are true logical opposites.**
- **Fairness:** both polarities of a family use the *same* seeded fillers; prompts differ only in polarity tokens.
- **Verifier determinism details (no interpretation gaps):** sentence counting (family 2) uses one fixed, documented rule (split on `.!?` followed by whitespace/end, ignoring empties) applied identically to both polarities — the rule need not be linguistically perfect, only consistent, since both polarities are graded by the same function. Word matching (family 1) is case-insensitive on word boundaries. Each verifier's exact rule is documented in its docstring and pinned by unit tests.
- **Trivial-satisfaction trap:** some negated constraints are trivially satisfied (a random sentence usually won't start with "Q"), faking a high negative pass rate. The roughly-symmetric-difficulty families (count floor/ceiling, lexical include/exclude) are load-bearing. **Always report per-family** so a trivially-easy negative cannot hide inside an average.

### Sizing & cost

~6 families × 2 polarities × ~30 prompts × 3 models (Haiku / Sonnet / Opus) ≈ **1,080 generations**. A few cents each → **~$20**, re-runnable. Enough samples per cell for a real gap signal.

---

## 4. Scope boundaries (YAGNI)

**In scope (Phase 1):** the six families, generation + deterministic grading, baseline gap measurement (H1, H2), raw `results.jsonl`, `pairs.jsonl` for Phase 2, findings chart + writeup, reproducibility metadata, verifier/family/analysis tests.

**Explicitly OUT of scope (each a deliberate "no," not an oversight):**
- Fine-tuning / any training code → Phase 2, separate spec.
- The H3 transfer test → Phase 2 (Phase 1 only generates its dataset).
- SFT-vs-DPO comparison → flagged as scope creep; not now.
- LLM-as-judge → deterministic verifiers only.
- Multi-provider abstraction → Anthropic only for now.
- Web UI / database → JSONL files suffice.

---

## 5. Success criteria

Phase 1 is done when:

1. All six families implemented with both polarities and passing verifier unit tests.
2. A full run produces `results.jsonl` across 3 models × 6 families × 2 polarities.
3. `analyze.py` produces a per-family, per-model positive-vs-negative gap table + chart.
4. H1 and H2 are answered from the data (gap exists? gap is general across families?), reported honestly including any family where it does NOT hold.
5. `pairs.jsonl` exists in a Phase-2-ready format.
6. A short writeup states the finding, the method, the caveats (esp. family 6), and links the raw data.
7. The run is reproducible from a fresh clone given an API key.

A clean **null** (no gap, or gap not general) satisfies these criteria and is a valid, publishable result.

---

## 6. Phase 2 preview (not built here)

QLoRA-SFT a 7B open base (e.g. Mistral 7B / Gemma 2 9B) on positives-only of seen families, then measure adherence lift on (a) held-out positive families and (b) the matched negated polarity of trained families → tests H3. ~$10–40 GPU. `pairs.jsonl` from Phase 1 is the training set. Its own spec.
