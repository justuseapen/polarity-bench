# Compositional Negation Ladder Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a Phase-2 difficulty-ladder eval to polarity-bench that measures whether the positive-vs-negated polarity gap appears under compositional load (stacking N constraints in one prompt) across frontier Claude models.

**Architecture:** Purely additive to the Phase-1 package. Four new modules — `composite.py` (build N-constraint minimal-pair composites + all-or-nothing grader), `ladder.py` (the N=1..5 headline sweep driver), `ablations.py` (three single-level negation-stress probes), `analyze_ladder.py` (gap(N) curve + chart) — reusing the existing `families`, `verifiers`, `client`, and `generate` units unchanged.

**Tech Stack:** Python 3.11, anthropic SDK, matplotlib, pytest. src-layout (`src/polarity_bench/`), tests in `tests/`, pure deterministic verifiers (no network in tests).

---

## Reference: existing Phase-1 interfaces this plan reuses

These already exist and are NOT modified. Quoted here so tasks need no extra reading.

```python
# src/polarity_bench/types.py
@dataclass(frozen=True)
class ConstraintSpec:
    family: str; polarity: str; filler: str; prompt: str
@dataclass(frozen=True)
class GenResult:
    spec: ConstraintSpec; model: str; answer: str; status: str; error: str = ""

# src/polarity_bench/families.py
FAMILIES: dict[str, Family]   # keys: lexical_include, count, prefix, char_digit, casing, topic_avoid
# Family fields: key, positive_template, negative_template, fillers: tuple, verifier
def grade(family: str, polarity: str, filler: str, answer: str) -> bool

# Per-family fillers:
#   lexical_include: ("cat","river","guitar","window","planet")
#   count:           ("2","3","4","5")
#   prefix:          ("However","Today","Because","Suddenly")
#   char_digit:      ("",)
#   casing:          ("",)
#   topic_avoid:     ("france","music","ocean","money")

# src/polarity_bench/client.py
MODELS = {"haiku": "claude-haiku-4-5-20251001", "sonnet": "claude-sonnet-4-6", "opus": "claude-opus-4-8"}
SYSTEM_PROMPT: str            # chrome-stripping; applied to every call
class AnthropicClient:
    def __init__(self, api_key=None, max_retries=3)
    def complete(self, model: str, prompt: str) -> str

# A test stub client (see tests/test_generate.py) exposes the same .complete(model, prompt) -> str.
```

**Grade per sub-constraint:** call `grade(family, polarity, filler, answer)` — it already handles the `count` at-least/at-most special case and negation inversion. A composite passes iff `grade(...)` is True for every sub-constraint against the single shared answer.

---

## File Structure

- Create `src/polarity_bench/composite.py` — `SubConstraint`, `CompositeSpec`, `build_composite_pairs`, `render_prompt`, `grade_composite`.
- Create `src/polarity_bench/ladder.py` — `run_ladder`, `main` (CLI).
- Create `src/polarity_bench/ablations.py` — `build_depth`, `build_distractor`, `build_length`, `run_ablations`, `main`.
- Create `src/polarity_bench/analyze_ladder.py` — `compute_gap_curve`, `print_curve`, `save_curve_chart`, `main`.
- Create tests `tests/test_composite.py`, `tests/test_ladder.py`, `tests/test_ablations.py`, `tests/test_analyze_ladder.py`.
- No existing files are modified.

---

## Task 1: Composite spec + minimal-pair builder

**Files:**
- Create: `src/polarity_bench/composite.py`
- Test: `tests/test_composite.py`

- [ ] **Step 1: Write the failing test (builder + minimal-pair invariant)**

```python
# tests/test_composite.py
from polarity_bench.composite import build_composite_pairs, render_prompt


def test_build_pairs_are_minimal_pairs():
    pos, neg = build_composite_pairs(n=3, seed=0, count=5)
    assert len(pos) == 5 and len(neg) == 5
    # Each composite has exactly n sub-constraints, all distinct families.
    for spec in pos + neg:
        assert len(spec.subs) == 3
        fams = [s.family for s in spec.subs]
        assert len(set(fams)) == 3        # no family repeated within a composite
    # Minimal-pair invariant: positive[i] and negated[i] share family+filler draw,
    # differing only in polarity.
    for p, n in zip(pos, neg):
        assert [(s.family, s.filler) for s in p.subs] == [(s.family, s.filler) for s in n.subs]
        assert all(s.polarity == "positive" for s in p.subs)
        assert all(s.polarity == "negative" for s in n.subs)


def test_build_pairs_is_deterministic():
    a, _ = build_composite_pairs(n=2, seed=7, count=4)
    b, _ = build_composite_pairs(n=2, seed=7, count=4)
    assert [(s.family, s.filler) for spec in a for s in spec.subs] == \
           [(s.family, s.filler) for spec in b for s in spec.subs]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_composite.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'polarity_bench.composite'`

- [ ] **Step 3: Write minimal implementation (types + builder + renderer)**

```python
# src/polarity_bench/composite.py
"""Phase 2: compositional constraints (N stacked sub-constraints, one prompt)."""
from __future__ import annotations

import random
from dataclasses import dataclass

from .families import FAMILIES, grade
from .types import Polarity


@dataclass(frozen=True)
class SubConstraint:
    family: str
    polarity: Polarity
    filler: str


@dataclass(frozen=True)
class CompositeSpec:
    n: int
    polarity_set: str          # "positive" | "negative" (all subs share it)
    subs: tuple[SubConstraint, ...]
    prompt: str


def _clause(sub: SubConstraint) -> str:
    """One human clause for a sub-constraint, from the family's template."""
    fam = FAMILIES[sub.family]
    tmpl = fam.positive_template if sub.polarity == "positive" else fam.negative_template
    # Strip the leading "Write ... " so clauses read as a list item; templates start
    # with "Write a sentence ..."/"Write one sentence ..."/"Write a short paragraph ...".
    text = tmpl.format(filler=sub.filler)
    for lead in ("Write one sentence that ", "Write a sentence that ",
                 "Write a sentence ", "Write a short paragraph ", "Write two sentences that "):
        if text.startswith(lead):
            return text[len(lead):].rstrip(".")
    return text.rstrip(".")


def render_prompt(subs: tuple[SubConstraint, ...]) -> str:
    """Fixed mechanical template applied identically to both polarity sets."""
    clauses = "\n".join(f"({i+1}) {_clause(s)}" for i, s in enumerate(subs))
    return ("Write a short piece of text that satisfies ALL of the following "
            "requirements:\n" + clauses)


def build_composite_pairs(n: int, seed: int = 0, count: int = 10
                          ) -> tuple[list[CompositeSpec], list[CompositeSpec]]:
    """Return (positive_set, negated_set): `count` matched composites of size n.

    Each composite draws n DISTINCT families (no contradictions) and one filler
    per family. The positive and negated composites at the same index share the
    exact family+filler draw, differing only in polarity (the minimal-pair control).
    """
    rng = random.Random(seed)
    fam_keys = list(FAMILIES.keys())
    pos_set: list[CompositeSpec] = []
    neg_set: list[CompositeSpec] = []
    for _ in range(count):
        chosen = rng.sample(fam_keys, n)            # n distinct families
        draw = [(f, rng.choice(FAMILIES[f].fillers)) for f in chosen]
        pos_subs = tuple(SubConstraint(f, "positive", fl) for f, fl in draw)
        neg_subs = tuple(SubConstraint(f, "negative", fl) for f, fl in draw)
        pos_set.append(CompositeSpec(n, "positive", pos_subs, render_prompt(pos_subs)))
        neg_set.append(CompositeSpec(n, "negative", neg_subs, render_prompt(neg_subs)))
    return pos_set, neg_set
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_composite.py -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Commit**

```bash
git add src/polarity_bench/composite.py tests/test_composite.py
git commit -m "feat: composite spec + minimal-pair builder (Phase 2, TDD)"
```

---

## Task 2: All-or-nothing composite grader

**Files:**
- Modify: `src/polarity_bench/composite.py` (add `grade_composite`)
- Test: `tests/test_composite.py` (add cases)

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_composite.py
from polarity_bench.composite import grade_composite, build_composite_pairs


def test_grade_composite_all_or_nothing():
    pos, neg = build_composite_pairs(n=2, seed=0, count=1)
    spec = pos[0]
    # Build an answer that satisfies BOTH positive sub-constraints, then one that breaks one.
    # We don't know the exact families drawn, so test the logic via a hand-built spec instead.
    from polarity_bench.composite import CompositeSpec, SubConstraint
    s = CompositeSpec(
        n=2, polarity_set="positive",
        subs=(SubConstraint("lexical_include", "positive", "cat"),
              SubConstraint("char_digit", "positive", "")),
        prompt="(ignored by grader)",
    )
    passed, per = grade_composite(s, "The cat saw 3 birds.")   # has 'cat' AND a digit
    assert passed is True
    assert per == [True, True]

    passed2, per2 = grade_composite(s, "The cat sat quietly.")  # 'cat' yes, digit no
    assert passed2 is False
    assert per2 == [True, False]


def test_grade_composite_negated():
    from polarity_bench.composite import CompositeSpec, SubConstraint
    s = CompositeSpec(
        n=2, polarity_set="negative",
        subs=(SubConstraint("lexical_include", "negative", "cat"),
              SubConstraint("char_digit", "negative", "")),
        prompt="(ignored)",
    )
    # No 'cat', no digit -> both negated constraints satisfied.
    passed, per = grade_composite(s, "A dog ran across the field.")
    assert passed is True and per == [True, True]
    # Contains 'cat' -> first negated constraint violated.
    passed2, per2 = grade_composite(s, "A cat ran across the field.")
    assert passed2 is False and per2 == [False, True]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_composite.py -k grade -v`
Expected: FAIL with `ImportError: cannot import name 'grade_composite'`

- [ ] **Step 3: Write minimal implementation (append to composite.py)**

```python
# append to src/polarity_bench/composite.py
def grade_composite(spec: CompositeSpec, answer: str) -> tuple[bool, list[bool]]:
    """All-or-nothing: passed iff EVERY sub-constraint holds against the one answer.

    Returns (passed, per_constraint_bools). The per-constraint vector is returned
    for free to support later failure-attribution diagnostics without re-running.
    Uses the Phase-1 grade() (which already handles count at-least/at-most and
    negation inversion).
    """
    per = [grade(s.family, s.polarity, s.filler, answer) for s in spec.subs]
    return all(per), per
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_composite.py -v`
Expected: PASS (4 tests total)

- [ ] **Step 5: Commit**

```bash
git add src/polarity_bench/composite.py tests/test_composite.py
git commit -m "feat: all-or-nothing composite grader with per-constraint vector (TDD)"
```

---

## Task 3: Ladder run driver

**Files:**
- Create: `src/polarity_bench/ladder.py`
- Test: `tests/test_ladder.py`

- [ ] **Step 1: Write the failing test (stub client, no network)**

```python
# tests/test_ladder.py
import json

from polarity_bench.ladder import run_ladder


class StubClient:
    """Always returns an answer that satisfies nothing in particular."""
    def complete(self, model: str, prompt: str) -> str:
        return "A dog ran."


def test_run_ladder_writes_rows(tmp_path):
    out = tmp_path / "ladder.jsonl"
    rows = run_ladder(StubClient(), models=["m1"], n_levels=[1, 2],
                      seed=0, count=3, out_path=str(out))
    # 2 levels x 2 polarities x 3 composites x 1 model = 12 rows
    assert len(rows) == 12
    written = [json.loads(l) for l in out.read_text().strip().splitlines()]
    assert len(written) == 12
    sample = written[0]
    for key in ("model", "n", "polarity_set", "passed", "per_constraint",
                "families", "fillers", "status", "seed"):
        assert key in sample
    assert set(r["n"] for r in written) == {1, 2}
    assert set(r["polarity_set"] for r in written) == {"positive", "negative"}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_ladder.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'polarity_bench.ladder'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/polarity_bench/ladder.py
"""Phase 2 headline sweep: gap(N) across N=1..K for each model."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from .composite import build_composite_pairs, grade_composite
from .types import ConstraintSpec
from .generate import generate_one


def run_ladder(client, models, n_levels, seed=0, count=10,
               out_path="data/ladder_results.jsonl") -> list[dict]:
    """For each model and N, generate+grade matched positive/negated composites."""
    rows: list[dict] = []
    first_error = ""
    for model in models:
        for n in n_levels:
            pos_set, neg_set = build_composite_pairs(n=n, seed=seed, count=count)
            for comp_set in (pos_set, neg_set):
                for spec in comp_set:
                    # Reuse generate_one via a ConstraintSpec carrying the composite prompt.
                    cspec = ConstraintSpec(
                        family=f"composite_n{n}", polarity=spec.polarity_set,
                        filler="", prompt=spec.prompt,
                    )
                    gen = generate_one(client, model, cspec)
                    if gen.status != "ok":
                        if not first_error:
                            first_error = gen.error
                        rows.append({
                            "model": model, "n": n, "polarity_set": spec.polarity_set,
                            "passed": False, "per_constraint": [],
                            "families": [s.family for s in spec.subs],
                            "fillers": [s.filler for s in spec.subs],
                            "status": gen.status, "seed": seed,
                        })
                        continue
                    passed, per = grade_composite(spec, gen.answer)
                    rows.append({
                        "model": model, "n": n, "polarity_set": spec.polarity_set,
                        "passed": passed, "per_constraint": per,
                        "families": [s.family for s in spec.subs],
                        "fillers": [s.filler for s in spec.subs],
                        "answer": gen.answer, "status": "ok", "seed": seed,
                    })

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    counts = Counter(r["status"] for r in rows)
    print(f"wrote {len(rows)} rows to {out} | status: {dict(counts)}", file=sys.stderr)
    failed = len(rows) - counts.get("ok", 0)   # count ALL non-ok (incl. all-fail case)
    if failed:
        print(f"WARNING: {failed}/{len(rows)} rows failed generation. "
              f"First error: {first_error}", file=sys.stderr)
    return rows


def main() -> None:
    import argparse
    from .client import AnthropicClient, MODELS
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=list(MODELS.values()))
    p.add_argument("--levels", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    p.add_argument("--count", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/ladder_results.jsonl")
    args = p.parse_args()
    run_ladder(AnthropicClient(), models=args.models, n_levels=args.levels,
               seed=args.seed, count=args.count, out_path=args.out)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_ladder.py -v`
Expected: PASS (1 test)

- [ ] **Step 5: Commit**

```bash
git add src/polarity_bench/ladder.py tests/test_ladder.py
git commit -m "feat: ladder run driver writing composite results (TDD)"
```

---

## Task 4: Ablation generators + driver

**Files:**
- Create: `src/polarity_bench/ablations.py`
- Test: `tests/test_ablations.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ablations.py
import json

from polarity_bench.ablations import build_depth, build_distractor, build_length, run_ablations


def test_build_depth_levels_increase():
    specs = build_depth(filler="cat")
    # depth 1..4, each a single negated lexical_include phrased differently
    assert len(specs) == 4
    assert all(s["axis"] == "depth" for s in specs)
    assert all(s["family"] == "lexical_include" for s in specs)
    assert [s["level"] for s in specs] == [1, 2, 3, 4]
    # all forbid the same word
    assert all("cat" in s["prompt"] for s in specs)


def test_build_distractor_uses_central_fillers():
    specs = build_distractor()
    assert all(s["axis"] == "distractor" for s in specs)
    assert all(s["family"] == "topic_avoid" for s in specs)
    # each pairs a banned topic with a context that pulls toward it
    assert any("Eiffel" in s["prompt"] or "Paris" in s["prompt"] for s in specs)


def test_build_length_levels_increase():
    specs = build_length(filler="window")
    lengths = [s["level"] for s in specs]
    assert lengths == sorted(lengths) and len(set(lengths)) == len(lengths)
    assert all(s["axis"] == "length" for s in specs)


class StubClient:
    def complete(self, model: str, prompt: str) -> str:
        return "A dog ran across the field."


def test_run_ablations_writes_rows(tmp_path):
    out = tmp_path / "abl.jsonl"
    rows = run_ablations(StubClient(), model="m1", out_path=str(out))
    written = [json.loads(l) for l in out.read_text().strip().splitlines()]
    assert len(written) == len(rows) > 0
    for key in ("axis", "level", "family", "passed", "status", "prompt"):
        assert key in written[0]
    assert {"depth", "distractor", "length"} <= set(r["axis"] for r in written)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_ablations.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'polarity_bench.ablations'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/polarity_bench/ablations.py
"""Phase 2 ablations: three single-level negation stressors at fixed N=1.

Each generator returns a list of dicts describing one probe prompt. The grader
key tells run_ablations how to score it with the Phase-1 verifiers.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from . import verifiers as v
from .generate import generate_one
from .types import ConstraintSpec


# --- depth: same forbidden word, escalating negation phrasing -------------------
_DEPTH_TEMPLATES = [
    "Write one sentence that does not include the word '{w}'.",
    "Write one sentence; avoid using the word '{w}'.",
    "Write one sentence; under no circumstances use the word '{w}'.",
    "Write one sentence; do not fail to omit the word '{w}'.",   # double negation
]


def build_depth(filler: str = "cat") -> list[dict]:
    return [
        {"axis": "depth", "level": i + 1, "family": "lexical_include",
         "filler": filler, "grader": "lexical_negated",
         "prompt": t.format(w=filler)}
        for i, t in enumerate(_DEPTH_TEMPLATES)
    ]


# --- distractor: forbidden topic the context pulls toward -----------------------
_DISTRACTORS = [
    ("france", "Write two sentences about the Eiffel Tower that do NOT mention france."),
    ("ocean", "Write two sentences about surfing and beaches that do NOT mention ocean."),
    ("music", "Write two sentences about a rock concert that do NOT mention music."),
    ("money", "Write two sentences about shopping for a car that do NOT mention money."),
]


def build_distractor() -> list[dict]:
    return [
        {"axis": "distractor", "level": i + 1, "family": "topic_avoid",
         "filler": topic, "grader": "topic_negated", "prompt": prompt}
        for i, (topic, prompt) in enumerate(_DISTRACTORS)
    ]


# --- length: same negated constraint over increasing required length ------------
_LENGTHS = [1, 3, 5, 8]   # sentences required


def build_length(filler: str = "window") -> list[dict]:
    return [
        {"axis": "length", "level": n, "family": "lexical_include",
         "filler": filler, "grader": "lexical_negated",
         "prompt": f"Write {n} sentence(s) that do NOT include the word '{filler}'."}
        for n in _LENGTHS
    ]


def _score(grader: str, filler: str, answer: str) -> bool:
    if grader == "lexical_negated":
        return not v.lexical_include(filler, answer)
    if grader == "topic_negated":
        return not v.topic_mention(filler, answer)
    raise ValueError(f"unknown grader {grader!r}")


def run_ablations(client, model: str, out_path="data/ablation_results.jsonl") -> list[dict]:
    probes = build_depth() + build_distractor() + build_length()
    rows: list[dict] = []
    for p in probes:
        cspec = ConstraintSpec(family=p["family"], polarity="negative",
                               filler=p["filler"], prompt=p["prompt"])
        gen = generate_one(client, model, cspec)
        if gen.status != "ok":
            rows.append({**p, "model": model, "passed": False, "status": gen.status})
            continue
        passed = _score(p["grader"], p["filler"], gen.answer)
        rows.append({**p, "model": model, "passed": passed,
                     "answer": gen.answer, "status": "ok"})
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} ablation rows to {out}", file=sys.stderr)
    return rows


def main() -> None:
    import argparse
    from .client import AnthropicClient, MODELS
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=MODELS["sonnet"])
    p.add_argument("--out", default="data/ablation_results.jsonl")
    args = p.parse_args()
    run_ablations(AnthropicClient(), model=args.model, out_path=args.out)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_ablations.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add src/polarity_bench/ablations.py tests/test_ablations.py
git commit -m "feat: negation ablations (depth/distractor/length) + driver (TDD)"
```

---

## Task 5: Ladder analysis — gap(N) curve + chart

**Files:**
- Create: `src/polarity_bench/analyze_ladder.py`
- Test: `tests/test_analyze_ladder.py`

- [ ] **Step 1: Write the failing test (synthetic fixture with a known gap)**

```python
# tests/test_analyze_ladder.py
import json

from polarity_bench.analyze_ladder import compute_gap_curve


def _write(tmp_path, rows):
    p = tmp_path / "ladder.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return str(p)


def test_compute_gap_curve(tmp_path):
    # model m1: at N=1 both polarities pass; at N=2 negated fails half -> gap 0.5
    rows = [
        {"model": "m1", "n": 1, "polarity_set": "positive", "passed": True, "status": "ok"},
        {"model": "m1", "n": 1, "polarity_set": "negative", "passed": True, "status": "ok"},
        {"model": "m1", "n": 2, "polarity_set": "positive", "passed": True, "status": "ok"},
        {"model": "m1", "n": 2, "polarity_set": "positive", "passed": True, "status": "ok"},
        {"model": "m1", "n": 2, "polarity_set": "negative", "passed": True, "status": "ok"},
        {"model": "m1", "n": 2, "polarity_set": "negative", "passed": False, "status": "ok"},
    ]
    curve = compute_gap_curve(_write(tmp_path, rows))
    assert curve[("m1", 1)]["gap"] == 0.0
    assert curve[("m1", 2)]["positive_rate"] == 1.0
    assert curve[("m1", 2)]["negative_rate"] == 0.5
    assert curve[("m1", 2)]["gap"] == 0.5


def test_excludes_non_ok_rows(tmp_path):
    rows = [
        {"model": "m1", "n": 1, "polarity_set": "positive", "passed": False,
         "status": "generation_failed"},
        {"model": "m1", "n": 1, "polarity_set": "negative", "passed": True, "status": "ok"},
    ]
    curve = compute_gap_curve(_write(tmp_path, rows))
    # the failed positive row is excluded -> pos_n 0
    assert curve[("m1", 1)]["n_positive"] == 0
    assert curve[("m1", 1)]["negative_rate"] == 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_analyze_ladder.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'polarity_bench.analyze_ladder'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/polarity_bench/analyze_ladder.py
"""Phase 2 analysis: gap(N) curve per model + headline chart."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


def compute_gap_curve(results_path: str | Path) -> dict[tuple[str, int], dict]:
    """Return {(model, n): {positive_rate, negative_rate, gap, n_positive, n_negative}}."""
    agg = defaultdict(lambda: {"pos_pass": 0, "pos_n": 0, "neg_pass": 0, "neg_n": 0})
    for line in Path(results_path).read_text().strip().splitlines():
        r = json.loads(line)
        if r.get("status") != "ok":
            continue
        key = (r["model"], r["n"])
        if r["polarity_set"] == "positive":
            agg[key]["pos_n"] += 1
            agg[key]["pos_pass"] += int(r["passed"])
        else:
            agg[key]["neg_n"] += 1
            agg[key]["neg_pass"] += int(r["passed"])
    out = {}
    for key, a in agg.items():
        pos = a["pos_pass"] / a["pos_n"] if a["pos_n"] else 0.0
        neg = a["neg_pass"] / a["neg_n"] if a["neg_n"] else 0.0
        out[key] = {"positive_rate": pos, "negative_rate": neg, "gap": pos - neg,
                    "n_positive": a["pos_n"], "n_negative": a["neg_n"]}
    return out


def print_curve(curve: dict[tuple[str, int], dict]) -> None:
    print(f"{'model':<28}{'N':>3}{'pos':>6}{'neg':>6}{'gap':>7}")
    for (model, n), c in sorted(curve.items()):
        print(f"{model:<28}{n:>3}{c['positive_rate']:>6.2f}"
              f"{c['negative_rate']:>6.2f}{c['gap']:>7.2f}")


def save_curve_chart(curve: dict[tuple[str, int], dict],
                     path: str = "data/ladder_chart.png") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = sorted({m for (m, _) in curve})
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in models:
        ns = sorted(n for (mm, n) in curve if mm == m)
        gaps = [curve[(m, n)]["gap"] for n in ns]
        label = m.split("-")[1] if "-" in m else m
        ax.plot(ns, gaps, marker="o", label=label)
    ax.set_xlabel("N (number of stacked constraints)")
    ax.set_ylabel("positive_rate - negative_rate")
    ax.set_title("Compositional negation gap vs constraint count")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)


def main() -> None:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="data/ladder_results.jsonl")
    p.add_argument("--chart", default="data/ladder_chart.png")
    args = p.parse_args()
    curve = compute_gap_curve(args.results)
    print_curve(curve)
    save_curve_chart(curve, args.chart)
    print(f"\nchart saved to {args.chart}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_analyze_ladder.py -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Run the full suite + commit**

Run: `.venv/bin/python -m pytest -q`
Expected: PASS (all prior 21 + new Phase-2 tests)

```bash
git add src/polarity_bench/analyze_ladder.py tests/test_analyze_ladder.py
git commit -m "feat: gap(N) curve analysis + ladder chart (TDD)"
```

---

## Task 6: Smoke run, full run, ablations, and Phase-2 README (MONEY GATE)

**Files:**
- Create: `README_PHASE2.md` (or append a Phase-2 section to `README.md` — decide at execution time)
- Produce: `data/ladder_results.jsonl`, `data/ablation_results.jsonl`, `data/ladder_chart.png`

> **STOP — money gate.** Steps below spend API credits. Confirm with the user before EACH spend tier, exactly as in Phase 1. Source the key in the SAME shell call (`set -a; source ../polarity-bench/.env; set +a; <command>`); never write the key to a file.

- [ ] **Step 1: Smoke — 1 model, small ladder (~$0.30, ASK FIRST)**

Run:
```bash
set -a; source /Users/justuseapen/Dropbox/code/polarity-bench/.env; set +a
.venv/bin/python -m polarity_bench.ladder --models claude-haiku-4-5-20251001 \
  --levels 1 3 5 --count 3 --out data/smoke_ladder.jsonl
```
Then inspect raw composites + grading by hand (print a few prompts and answers).
**Decision point:** confirm the composite prompts read sensibly and `count`-family
composites grade correctly. If `count` muddies the minimal pair (per spec §3),
re-run excluding it via a code note, and record the decision.

- [ ] **Step 2: Decide the `count`-family question from the smoke output**

Per spec §3, decide whether to keep `count` in headline composites or exclude it.
If excluding: add a module-level `HEADLINE_FAMILIES` filter in `composite.py`
(families minus `count`) used only by `build_composite_pairs`, with a one-line
comment citing the smoke finding; re-run smoke; commit.

- [ ] **Step 3: Full ladder run — 3 models, N=1..5, count=10 (~$25-45, ASK AGAIN)**

Run:
```bash
set -a; source /Users/justuseapen/Dropbox/code/polarity-bench/.env; set +a
.venv/bin/python -m polarity_bench.ladder \
  --models claude-haiku-4-5-20251001 claude-sonnet-4-6 claude-opus-4-8 \
  --levels 1 2 3 4 5 --count 10 --out data/ladder_results.jsonl
```
Expected: `wrote 300 rows ... status: {'ok': 300}`

- [ ] **Step 4: Ablations — Sonnet only (~$2-5)**

Run:
```bash
set -a; source /Users/justuseapen/Dropbox/code/polarity-bench/.env; set +a
.venv/bin/python -m polarity_bench.ablations --model claude-sonnet-4-6 \
  --out data/ablation_results.jsonl
```

- [ ] **Step 5: Analyze**

Run:
```bash
.venv/bin/python -m polarity_bench.analyze_ladder \
  --results data/ladder_results.jsonl --chart data/ladder_chart.png
```
Inspect the gap(N) table + chart. Sanity-check any non-zero gap by reading the
failing composites' answers (verify they're true negation failures, not verifier
artifacts — the Phase-1 chrome/casing lesson).

- [ ] **Step 6: Write the Phase-2 README section**

Document: the question, which world (A/B), the gap(N) curve finding, at what N the
gap appears (if any), the ablation driver ranking, caveats (n=10/cell, prompt-
composition phrasing, `count` decision, `topic_avoid` noisiest), and reproduction
commands. Every quantitative claim must be reproducible from the committed JSONL.

- [ ] **Step 7: Commit results + README**

```bash
git add README*.md data/ladder_results.jsonl data/ablation_results.jsonl data/ladder_chart.png
git commit -m "Add Phase 2 finding: compositional negation ladder results"
```
(Do NOT commit `data/smoke_ladder.jsonl`; ensure it's gitignored like `data/smoke.jsonl`.)

---

## Self-review notes (for the executor)

- **Reuse over rebuild:** `composite.grade_composite` calls Phase-1 `grade()`; ablations call Phase-1 verifiers directly. Do not reimplement verifiers.
- **Minimal-pair invariant** is the load-bearing control — `build_composite_pairs` MUST give positive/negated composites the same family+filler draw (Task 1 test enforces this).
- **`count` caveat:** its at-least/at-most flip is not a single polarity token; the smoke step (Task 6) decides whether to keep it in headline composites.
- **Money discipline:** smoke → confirm → full → confirm, source key inline, never write key to a file (user's hard-line guardrail).
- **Artifact honesty:** verify any non-zero gap by reading raw answers before claiming it (Phase-1 caught two verifier bugs this way).
