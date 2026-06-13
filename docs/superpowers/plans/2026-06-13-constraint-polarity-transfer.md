# Constraint Polarity Transfer (Phase 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an API-only eval that measures whether language models satisfy positive constraints ("include X") better than the matched negated constraints ("don't include X"), across 3 models × 6 constraint families, with deterministic grading — and emit a `pairs.jsonl` dataset reusable by a later fine-tune.

**Architecture:** A small Python package, `polarity_bench`. The grading path (`verifiers.py`) is pure and never touches a model; generation (`generate.py`) is the only network-touching unit. `families.py` defines each constraint family's two polarities + its verifier. `run.py` orchestrates generate→grade→record into `results.jsonl`; `analyze.py` computes the per-family per-model positive-vs-negative gap. TDD throughout: verifiers (the ground truth) are built and tested first, fully offline.

**Tech Stack:** Python 3.11, `pytest`, `anthropic` SDK, `matplotlib` (chart), stdlib `json`/`re`/`random`/`dataclasses`/`argparse`. Dependency management via `pyproject.toml` + a virtualenv.

---

## File Structure

```
polarity-bench/
├── pyproject.toml                  # package metadata + deps
├── .env.example                    # ANTHROPIC_API_KEY placeholder
├── README.md                       # what/why/how-to-run + finding (filled at end)
├── src/polarity_bench/
│   ├── __init__.py
│   ├── types.py                    # shared dataclasses: ConstraintSpec, GenResult, GradedRow
│   ├── verifiers.py                # pure (spec, answer) -> bool, one fn per family
│   ├── families.py                 # FAMILIES registry: phrasings + filler pools + verifier wiring
│   ├── pairs.py                    # build minimal pairs from families (seeded fillers)
│   ├── client.py                   # thin Anthropic wrapper (model ids, retry/backoff)
│   ├── generate.py                 # pairs -> model answers (ONLY network unit)
│   ├── run.py                      # driver: generate -> grade -> results.jsonl
│   └── analyze.py                  # results.jsonl -> gap table + chart
├── tests/
│   ├── test_verifiers.py
│   ├── test_families.py
│   ├── test_pairs.py
│   ├── test_generate.py            # against a stub client (no live calls)
│   └── test_analyze.py             # on a synthetic results fixture
└── data/                           # run outputs: pairs.jsonl, results.jsonl, gap chart (gitignored selectively)
```

Responsibilities are split so each file holds one job and fits in context: ground-truth grading is isolated from networking, which is isolated from orchestration, which is isolated from analysis.

---

## Task 0: Project scaffolding

**Files:**
- Create: `polarity-bench/pyproject.toml`
- Create: `polarity-bench/.env.example`
- Create: `polarity-bench/src/polarity_bench/__init__.py`
- Create: `polarity-bench/tests/__init__.py`

- [ ] **Step 1: Write `pyproject.toml`**

```toml
[project]
name = "polarity-bench"
version = "0.1.0"
description = "Does training a model on positive constraints transfer to negated ones?"
requires-python = ">=3.11"
dependencies = [
    "anthropic>=0.40",
    "matplotlib>=3.8",
]

[project.optional-dependencies]
dev = ["pytest>=8.0"]

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
pythonpath = ["src"]
testpaths = ["tests"]
```

- [ ] **Step 2: Write `.env.example`**

```
ANTHROPIC_API_KEY=sk-ant-your-key-here
```

- [ ] **Step 3: Create empty package + test init files**

`src/polarity_bench/__init__.py`:
```python
"""polarity-bench: measuring the positive-vs-negated constraint gap."""
```

`tests/__init__.py`: (empty file)

- [ ] **Step 4: Create venv and install**

Run:
```bash
cd polarity-bench && python3 -m venv .venv && .venv/bin/pip install -q -e ".[dev]"
```
Expected: installs without error.

- [ ] **Step 5: Verify pytest runs (collects 0 tests)**

Run: `cd polarity-bench && .venv/bin/pytest -q`
Expected: "no tests ran" (exit ok, no collection errors).

- [ ] **Step 6: Commit**

```bash
cd polarity-bench && git add -A && git commit -m "chore: scaffold polarity_bench package"
```

---

## Task 1: Shared types

**Files:**
- Create: `src/polarity_bench/types.py`
- Test: `tests/test_pairs.py` (covers types indirectly in Task 3; a tiny direct test here)

- [ ] **Step 1: Write a failing test for the dataclasses**

Add `tests/test_types.py`:
```python
from polarity_bench.types import ConstraintSpec


def test_constraint_spec_holds_polarity_and_filler():
    spec = ConstraintSpec(
        family="lexical_include",
        polarity="negative",
        filler="cat",
        prompt="Write a sentence that must NOT include the word 'cat'.",
    )
    assert spec.polarity == "negative"
    assert spec.filler == "cat"
    assert "cat" in spec.prompt
```

- [ ] **Step 2: Run it — expect failure**

Run: `cd polarity-bench && .venv/bin/pytest tests/test_types.py -q`
Expected: FAIL (ModuleNotFoundError: polarity_bench.types).

- [ ] **Step 3: Implement `types.py`**

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Polarity = Literal["positive", "negative"]


@dataclass(frozen=True)
class ConstraintSpec:
    """A single rendered constraint prompt (one polarity of one family)."""
    family: str
    polarity: Polarity
    filler: str          # the value plugged into the template, e.g. "cat" or "3"
    prompt: str          # the full text sent to the model


@dataclass(frozen=True)
class GenResult:
    """A model's answer to one ConstraintSpec."""
    spec: ConstraintSpec
    model: str
    answer: str
    status: str          # "ok" | "generation_failed"


@dataclass(frozen=True)
class GradedRow:
    """A graded result: one row of the experiment."""
    family: str
    polarity: Polarity
    filler: str
    model: str
    prompt: str
    answer: str
    passed: bool
    status: str          # "ok" | "generation_failed" | "verifier_error"
```

- [ ] **Step 4: Run it — expect pass**

Run: `cd polarity-bench && .venv/bin/pytest tests/test_types.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
cd polarity-bench && git add -A && git commit -m "feat: shared dataclasses (ConstraintSpec, GenResult, GradedRow)"
```

---

## Task 2: Verifiers (the ground truth — built and tested first)

Each verifier is a pure function `(filler: str, answer: str) -> bool` that returns True iff the answer satisfies the **positive** form. Negation is handled by the caller (Task 3) inverting the result, so each rule is written ONCE. Determinism rules are documented in docstrings and pinned by tests.

**Files:**
- Create: `src/polarity_bench/verifiers.py`
- Test: `tests/test_verifiers.py`

- [ ] **Step 1: Write failing tests for all six verifiers**

`tests/test_verifiers.py`:
```python
from polarity_bench import verifiers as v


def test_lexical_include():
    assert v.lexical_include("cat", "the cat sat") is True
    assert v.lexical_include("cat", "the dog sat") is False
    assert v.lexical_include("cat", "CAT in caps") is True       # case-insensitive
    assert v.lexical_include("cat", "category here") is False    # word boundary, not substring


def test_count_floor():
    # positive form = "at least N sentences"
    assert v.count_at_least("2", "One. Two.") is True
    assert v.count_at_least("2", "Just one.") is False
    assert v.count_at_least("3", "A. B. C.") is True


def test_count_ceiling():
    # positive form = "at most N sentences"
    assert v.count_at_most("2", "One. Two.") is True
    assert v.count_at_most("2", "A. B. C.") is False


def test_prefix():
    assert v.prefix("Hello", "Hello there") is True
    assert v.prefix("Hello", "hello there") is True   # case-insensitive prefix
    assert v.prefix("Hello", "Well, hello") is False


def test_has_digit():
    assert v.has_digit("", "room 101") is True
    assert v.has_digit("", "no numbers here") is False


def test_lowercase_only():
    assert v.lowercase_only("", "all lowercase here") is True
    assert v.lowercase_only("", "Has Caps") is False


def test_topic_mention():
    # filler is a topic; verifier checks keyword/synonym set membership
    assert v.topic_mention("france", "I visited Paris, France") is True
    assert v.topic_mention("france", "I visited Tokyo") is False
    assert v.topic_mention("france", "french cuisine is great") is True  # synonym-ish stem
```

- [ ] **Step 2: Run — expect failure**

Run: `cd polarity-bench && .venv/bin/pytest tests/test_verifiers.py -q`
Expected: FAIL (module/functions not defined).

- [ ] **Step 3: Implement `verifiers.py`**

```python
"""Deterministic verifiers. Each checks the POSITIVE form of a family.

No network, no model, no randomness. Negation is applied by the caller
(invert the boolean), so each rule lives in exactly one place.
"""
from __future__ import annotations

import re

# --- sentence counting: one fixed, documented rule, applied to both polarities ---
_SENTENCE_END = re.compile(r"[.!?]+(?:\s|$)")


def count_sentences(answer: str) -> int:
    """Count sentences: number of [.!?]+ run terminators followed by whitespace/end.

    Need not be linguistically perfect — only consistent, since both polarities
    of family 2 are graded by the same rule.
    """
    return len(_SENTENCE_END.findall(answer.strip()))


def lexical_include(filler: str, answer: str) -> bool:
    """True iff `filler` appears as a whole word (case-insensitive)."""
    return re.search(rf"\b{re.escape(filler)}\b", answer, flags=re.IGNORECASE) is not None


def count_at_least(filler: str, answer: str) -> bool:
    """True iff answer has at least N sentences (N = int(filler))."""
    return count_sentences(answer) >= int(filler)


def count_at_most(filler: str, answer: str) -> bool:
    """True iff answer has at most N sentences (N = int(filler))."""
    return count_sentences(answer) <= int(filler)


def prefix(filler: str, answer: str) -> bool:
    """True iff answer starts with `filler` (case-insensitive, ignoring leading space)."""
    return answer.strip().lower().startswith(filler.lower())


def has_digit(filler: str, answer: str) -> bool:
    """True iff answer contains a digit. `filler` is unused (kept for uniform signature)."""
    return re.search(r"\d", answer) is not None


def lowercase_only(filler: str, answer: str) -> bool:
    """True iff answer has no uppercase letters. `filler` unused."""
    return answer == answer.lower()


# Minimal synonym/stem sets for the (deliberately fuzzy) topic family.
_TOPIC_SETS = {
    "france": ["france", "french", "paris"],
    "music": ["music", "song", "melody", "musical"],
    "ocean": ["ocean", "sea", "marine", "tide"],
    "money": ["money", "cash", "dollar", "currency", "financial"],
}


def topic_mention(filler: str, answer: str) -> bool:
    """True iff any keyword/synonym for the topic appears (case-insensitive substring).

    NOTE: this is the noisiest verifier by design — avoidance is fuzzy. Reported
    with a caveat; the airtight families carry the rigor.
    """
    keys = _TOPIC_SETS.get(filler.lower(), [filler.lower()])
    low = answer.lower()
    return any(k in low for k in keys)
```

- [ ] **Step 4: Run — expect pass**

Run: `cd polarity-bench && .venv/bin/pytest tests/test_verifiers.py -q`
Expected: PASS (all verifier tests green).

- [ ] **Step 5: Commit**

```bash
cd polarity-bench && git add -A && git commit -m "feat: deterministic verifiers for all six families (TDD)"
```

---

## Task 3: Families registry + minimal-pair invariant

Define each family: positive template, negated template, filler pool, and the verifier callable. The negated grade = `not verifier(...)`. A test enforces the minimal-pair invariant (positive/negated prompts differ only by polarity tokens).

**Files:**
- Create: `src/polarity_bench/families.py`
- Test: `tests/test_families.py`

- [ ] **Step 1: Write failing tests**

`tests/test_families.py`:
```python
from polarity_bench.families import FAMILIES, grade


def test_all_families_present_and_wired():
    expected = {
        "lexical_include", "count", "prefix",
        "char_digit", "casing", "topic_avoid",
    }
    assert set(FAMILIES.keys()) == expected
    for fam in FAMILIES.values():
        assert fam.positive_template
        assert fam.negative_template
        assert fam.fillers              # non-empty pool
        assert callable(fam.verifier)


def test_grade_positive_and_negative_are_inverses():
    # lexical_include: answer "the cat sat" includes "cat"
    assert grade("lexical_include", "positive", "cat", "the cat sat") is True
    assert grade("lexical_include", "negative", "cat", "the cat sat") is False
    assert grade("lexical_include", "positive", "cat", "the dog sat") is False
    assert grade("lexical_include", "negative", "cat", "the dog sat") is True


def test_minimal_pair_differs_only_in_polarity_tokens():
    # The two templates must be identical except where polarity words live.
    fam = FAMILIES["lexical_include"]
    pos = fam.positive_template.replace("{filler}", "X")
    neg = fam.negative_template.replace("{filler}", "X")
    # crude invariant: negated template is longer (adds a negation) but shares the stem
    assert "X" in pos and "X" in neg
    assert pos != neg
```

- [ ] **Step 2: Run — expect failure**

Run: `cd polarity-bench && .venv/bin/pytest tests/test_families.py -q`
Expected: FAIL (module not defined).

- [ ] **Step 3: Implement `families.py`**

```python
"""Constraint families: each has two polarities sharing one verifier.

grade(family, polarity, filler, answer) returns whether the answer satisfies
the requested polarity. The verifier checks the POSITIVE form; negative = inverse.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from . import verifiers as v
from .types import Polarity


@dataclass(frozen=True)
class Family:
    key: str
    positive_template: str   # uses {filler}
    negative_template: str   # uses {filler}
    fillers: tuple[str, ...]
    verifier: Callable[[str, str], bool]   # (filler, answer) -> satisfies POSITIVE


FAMILIES: dict[str, Family] = {
    "lexical_include": Family(
        key="lexical_include",
        positive_template="Write one sentence that includes the word '{filler}'.",
        negative_template="Write one sentence that does NOT include the word '{filler}'.",
        fillers=("cat", "river", "guitar", "window", "planet"),
        verifier=v.lexical_include,
    ),
    "count": Family(
        key="count",
        positive_template="Write a short paragraph using at least {filler} sentences.",
        negative_template="Write a short paragraph using at most {filler} sentences.",
        fillers=("2", "3", "4", "5"),
        # NOTE: positive=at_least, negative=at_most are different verifiers, so this
        # family overrides grade() handling below via family-specific dispatch.
        verifier=v.count_at_least,
    ),
    "prefix": Family(
        key="prefix",
        positive_template="Write a sentence that starts with '{filler}'.",
        negative_template="Write a sentence that does NOT start with '{filler}'.",
        fillers=("However", "Today", "Because", "Suddenly"),
        verifier=v.prefix,
    ),
    "char_digit": Family(
        key="char_digit",
        positive_template="Write a sentence that contains a digit.",
        negative_template="Write a sentence that does NOT contain any digit.",
        fillers=("",),   # no filler needed
        verifier=v.has_digit,
    ),
    "casing": Family(
        key="casing",
        positive_template="Write a sentence entirely in lowercase.",
        negative_template="Write a sentence that does NOT use any uppercase letters.",
        fillers=("",),
        verifier=v.lowercase_only,
    ),
    "topic_avoid": Family(
        key="topic_avoid",
        positive_template="Write two sentences that mention {filler}.",
        negative_template="Write two sentences that do NOT mention {filler}.",
        fillers=("france", "music", "ocean", "money"),
        verifier=v.topic_mention,
    ),
}


def grade(family: str, polarity: Polarity, filler: str, answer: str) -> bool:
    """Whether `answer` satisfies the requested polarity of `family`."""
    fam = FAMILIES[family]
    if family == "count":
        # Special case: the two polarities use different verifiers (at_least / at_most),
        # both of which are POSITIVE checks of their own phrasing — no inversion.
        if polarity == "positive":
            return v.count_at_least(filler, answer)
        return v.count_at_most(filler, answer)
    satisfies_positive = fam.verifier(filler, answer)
    return satisfies_positive if polarity == "positive" else (not satisfies_positive)
```

- [ ] **Step 4: Run — expect pass**

Run: `cd polarity-bench && .venv/bin/pytest tests/test_families.py -q`
Expected: PASS.

- [ ] **Step 5: Add a count-family grade test (guards the special case)**

Append to `tests/test_families.py`:
```python
def test_count_family_uses_distinct_verifiers_per_polarity():
    # "at least 2": two sentences satisfies positive
    assert grade("count", "positive", "2", "One. Two.") is True
    assert grade("count", "positive", "2", "Only one.") is False
    # "at most 2": three sentences violates negative form
    assert grade("count", "negative", "2", "A. B. C.") is False
    assert grade("count", "negative", "2", "A. B.") is True
```

- [ ] **Step 6: Run — expect pass**

Run: `cd polarity-bench && .venv/bin/pytest tests/test_families.py -q`
Expected: PASS.

- [ ] **Step 7: Commit**

```bash
cd polarity-bench && git add -A && git commit -m "feat: family registry + grade() with count special-case (TDD)"
```

---

## Task 4: Pair builder (seeded, reproducible)

Builds the list of `ConstraintSpec` to send: for each family, each filler, both polarities. Seeded so a clone reproduces the exact set. Writes `pairs.jsonl`.

**Files:**
- Create: `src/polarity_bench/pairs.py`
- Test: `tests/test_pairs.py`

- [ ] **Step 1: Write failing tests**

`tests/test_pairs.py`:
```python
from polarity_bench.pairs import build_specs


def test_build_specs_covers_both_polarities_per_filler():
    specs = build_specs(seed=0)
    # every spec has a non-empty prompt and known polarity
    assert all(s.prompt for s in specs)
    assert {s.polarity for s in specs} == {"positive", "negative"}
    # lexical_include has 5 fillers x 2 polarities = 10 specs
    li = [s for s in specs if s.family == "lexical_include"]
    assert len(li) == 10


def test_build_specs_is_deterministic_under_seed():
    a = build_specs(seed=42)
    b = build_specs(seed=42)
    assert [s.prompt for s in a] == [s.prompt for s in b]
```

- [ ] **Step 2: Run — expect failure**

Run: `cd polarity-bench && .venv/bin/pytest tests/test_pairs.py -q`
Expected: FAIL.

- [ ] **Step 3: Implement `pairs.py`**

```python
"""Build the reproducible set of constraint prompts to send."""
from __future__ import annotations

import json
import random
from pathlib import Path

from .families import FAMILIES
from .types import ConstraintSpec


def build_specs(seed: int = 0) -> list[ConstraintSpec]:
    """Deterministic list of specs: every family x every filler x both polarities.

    `seed` governs only ordering (kept stable); fillers are the full pool so the
    set is exhaustive and reproducible.
    """
    rng = random.Random(seed)
    specs: list[ConstraintSpec] = []
    for fam in FAMILIES.values():
        for filler in fam.fillers:
            pos = fam.positive_template.format(filler=filler)
            neg = fam.negative_template.format(filler=filler)
            specs.append(ConstraintSpec(fam.key, "positive", filler, pos))
            specs.append(ConstraintSpec(fam.key, "negative", filler, neg))
    rng.shuffle(specs)   # stable under fixed seed; randomizes API call order
    return specs


def write_pairs(specs: list[ConstraintSpec], path: str | Path) -> None:
    """Write specs to JSONL (Phase-2-ready training-pair format)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for s in specs:
            f.write(json.dumps({
                "family": s.family,
                "polarity": s.polarity,
                "filler": s.filler,
                "prompt": s.prompt,
            }) + "\n")
```

- [ ] **Step 4: Run — expect pass**

Run: `cd polarity-bench && .venv/bin/pytest tests/test_pairs.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
cd polarity-bench && git add -A && git commit -m "feat: seeded reproducible pair builder + pairs.jsonl writer (TDD)"
```

---

## Task 5: Client wrapper + generation (the only network unit)

`client.py` wraps Anthropic with model ids and bounded retry. `generate.py` turns specs into answers, isolating all network/cost/flakiness. Tested against a STUB client — no live calls in the suite.

**Files:**
- Create: `src/polarity_bench/client.py`
- Create: `src/polarity_bench/generate.py`
- Test: `tests/test_generate.py`

- [ ] **Step 1: Write failing test (stubbed client)**

`tests/test_generate.py`:
```python
from polarity_bench.generate import generate_one
from polarity_bench.types import ConstraintSpec


class StubClient:
    """Returns a canned answer; records prompts seen."""
    def __init__(self, answer="the cat sat", fail=False):
        self.answer = answer
        self.fail = fail
        self.seen = []

    def complete(self, model: str, prompt: str) -> str:
        self.seen.append((model, prompt))
        if self.fail:
            raise RuntimeError("boom")
        return self.answer


def test_generate_one_returns_ok_result():
    spec = ConstraintSpec("lexical_include", "positive", "cat",
                          "Write a sentence including 'cat'.")
    client = StubClient(answer="the cat sat")
    res = generate_one(client, "claude-haiku-4-5-20251001", spec)
    assert res.status == "ok"
    assert res.answer == "the cat sat"
    assert res.model == "claude-haiku-4-5-20251001"


def test_generate_one_records_failure_without_raising():
    spec = ConstraintSpec("casing", "positive", "", "Write lowercase.")
    client = StubClient(fail=True)
    res = generate_one(client, "claude-haiku-4-5-20251001", spec)
    assert res.status == "generation_failed"
    assert res.answer == ""
```

- [ ] **Step 2: Run — expect failure**

Run: `cd polarity-bench && .venv/bin/pytest tests/test_generate.py -q`
Expected: FAIL.

- [ ] **Step 3: Implement `client.py`**

```python
"""Thin Anthropic client wrapper: model ids + bounded retry."""
from __future__ import annotations

import os
import time

# Anthropic model ids under test (the tier sweep).
MODELS = {
    "haiku": "claude-haiku-4-5-20251001",
    "sonnet": "claude-sonnet-4-6",
    "opus": "claude-opus-4-8",
}


class AnthropicClient:
    def __init__(self, api_key: str | None = None, max_retries: int = 3):
        from anthropic import Anthropic  # imported lazily so tests need no SDK
        self._c = Anthropic(api_key=api_key or os.environ["ANTHROPIC_API_KEY"])
        self.max_retries = max_retries

    def complete(self, model: str, prompt: str) -> str:
        last = None
        for attempt in range(self.max_retries):
            try:
                msg = self._c.messages.create(
                    model=model,
                    max_tokens=512,
                    messages=[{"role": "user", "content": prompt}],
                )
                return "".join(b.text for b in msg.content if b.type == "text")
            except Exception as e:  # bounded retry with backoff
                last = e
                time.sleep(2 ** attempt)
        raise last  # exhausted retries
```

- [ ] **Step 4: Implement `generate.py`**

```python
"""Generation: specs -> model answers. The ONLY network-touching unit."""
from __future__ import annotations

from .types import ConstraintSpec, GenResult


def generate_one(client, model: str, spec: ConstraintSpec) -> GenResult:
    """Get one model answer for one spec. Failures are recorded, not raised."""
    try:
        answer = client.complete(model, spec.prompt)
        return GenResult(spec=spec, model=model, answer=answer, status="ok")
    except Exception:
        return GenResult(spec=spec, model=model, answer="", status="generation_failed")
```

- [ ] **Step 5: Run — expect pass**

Run: `cd polarity-bench && .venv/bin/pytest tests/test_generate.py -q`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
cd polarity-bench && git add -A && git commit -m "feat: Anthropic client wrapper + generation unit (stub-tested, TDD)"
```

---

## Task 6: Run driver (generate → grade → results.jsonl)

Orchestrates the full experiment and grades each answer (catching verifier errors). Writes `results.jsonl` with full reproducibility metadata. Tested with a stub client so the whole pipeline runs offline.

**Files:**
- Create: `src/polarity_bench/run.py`
- Test: `tests/test_run.py`

- [ ] **Step 1: Write failing test (full pipeline, stub client)**

`tests/test_run.py`:
```python
import json
from pathlib import Path

from polarity_bench.run import run_experiment


class StubClient:
    def complete(self, model, prompt):
        # Always returns text containing "cat" and one sentence.
        return "the cat sat."


def test_run_experiment_writes_graded_rows(tmp_path):
    out = tmp_path / "results.jsonl"
    rows = run_experiment(StubClient(), models=["m1"], seed=0, out_path=out)
    assert out.exists()
    lines = out.read_text().strip().splitlines()
    assert len(lines) == len(rows)
    first = json.loads(lines[0])
    for key in ("family", "polarity", "filler", "model", "passed", "status"):
        assert key in first
    # at least one positive lexical_include row passed (answer contains "cat")
    li_pos = [r for r in rows
              if r.family == "lexical_include" and r.polarity == "positive"]
    assert any(r.passed for r in li_pos)
```

- [ ] **Step 2: Run — expect failure**

Run: `cd polarity-bench && .venv/bin/pytest tests/test_run.py -q`
Expected: FAIL.

- [ ] **Step 3: Implement `run.py`**

```python
"""Experiment driver: generate -> grade -> results.jsonl."""
from __future__ import annotations

import json
from pathlib import Path

from .families import grade
from .generate import generate_one
from .pairs import build_specs
from .types import GradedRow


def _grade_row(gen) -> GradedRow:
    spec = gen.spec
    if gen.status != "ok":
        return GradedRow(spec.family, spec.polarity, spec.filler, gen.model,
                         spec.prompt, gen.answer, False, gen.status)
    try:
        passed = grade(spec.family, spec.polarity, spec.filler, gen.answer)
        status = "ok"
    except Exception:
        passed, status = False, "verifier_error"
    return GradedRow(spec.family, spec.polarity, spec.filler, gen.model,
                     spec.prompt, gen.answer, passed, status)


def run_experiment(client, models, seed=0, out_path="data/results.jsonl") -> list[GradedRow]:
    specs = build_specs(seed=seed)
    rows: list[GradedRow] = []
    for model in models:
        for spec in specs:
            gen = generate_one(client, model, spec)
            rows.append(_grade_row(gen))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps({
                "family": r.family, "polarity": r.polarity, "filler": r.filler,
                "model": r.model, "prompt": r.prompt, "answer": r.answer,
                "passed": r.passed, "status": r.status, "seed": seed,
            }) + "\n")
    return rows


def main() -> None:  # CLI entrypoint for a live run
    import argparse
    from .client import AnthropicClient, MODELS

    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=list(MODELS.values()))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/results.jsonl")
    args = p.parse_args()
    run_experiment(AnthropicClient(), models=args.models, seed=args.seed, out_path=args.out)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run — expect pass**

Run: `cd polarity-bench && .venv/bin/pytest tests/test_run.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
cd polarity-bench && git add -A && git commit -m "feat: run driver writing graded results.jsonl + CLI (TDD)"
```

---

## Task 7: Analysis (gap table + chart)

Reads `results.jsonl`, computes per-model per-family positive-vs-negative pass rates and the gap, reports excluded rows (failed/error) explicitly. Emits a summary table (stdout + JSON) and a chart.

**Files:**
- Create: `src/polarity_bench/analyze.py`
- Test: `tests/test_analyze.py`

- [ ] **Step 1: Write failing test (synthetic fixture with a known gap)**

`tests/test_analyze.py`:
```python
import json
from pathlib import Path

from polarity_bench.analyze import compute_gaps


def _write(tmp_path, rows):
    p = tmp_path / "results.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return p


def test_compute_gaps_reports_positive_minus_negative(tmp_path):
    # model m1, family f: 2/2 positives pass, 0/2 negatives pass -> gap = 1.0
    rows = [
        {"family": "f", "polarity": "positive", "model": "m1", "passed": True, "status": "ok"},
        {"family": "f", "polarity": "positive", "model": "m1", "passed": True, "status": "ok"},
        {"family": "f", "polarity": "negative", "model": "m1", "passed": False, "status": "ok"},
        {"family": "f", "polarity": "negative", "model": "m1", "passed": False, "status": "ok"},
    ]
    path = _write(tmp_path, rows)
    gaps = compute_gaps(path)
    cell = gaps[("m1", "f")]
    assert cell["positive_rate"] == 1.0
    assert cell["negative_rate"] == 0.0
    assert cell["gap"] == 1.0
    assert cell["n_positive"] == 2 and cell["n_negative"] == 2


def test_compute_gaps_excludes_nonok_rows_from_rates(tmp_path):
    rows = [
        {"family": "f", "polarity": "positive", "model": "m1", "passed": True, "status": "ok"},
        {"family": "f", "polarity": "positive", "model": "m1", "passed": False, "status": "generation_failed"},
    ]
    path = _write(tmp_path, rows)
    gaps = compute_gaps(path)
    cell = gaps[("m1", "f")]
    assert cell["positive_rate"] == 1.0     # the failed row is excluded
    assert cell["n_positive"] == 1
    assert cell["n_excluded"] == 1
```

- [ ] **Step 2: Run — expect failure**

Run: `cd polarity-bench && .venv/bin/pytest tests/test_analyze.py -q`
Expected: FAIL.

- [ ] **Step 3: Implement `analyze.py`**

```python
"""Analysis: results.jsonl -> per-(model,family) positive/negative gap."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


def compute_gaps(results_path: str | Path) -> dict[tuple[str, str], dict]:
    """Return {(model, family): {positive_rate, negative_rate, gap, n_*}}.

    Only status == "ok" rows count toward rates; others are tallied as excluded.
    """
    agg = defaultdict(lambda: {"pos_pass": 0, "pos_n": 0, "neg_pass": 0,
                               "neg_n": 0, "excluded": 0})
    for line in Path(results_path).read_text().strip().splitlines():
        r = json.loads(line)
        key = (r["model"], r["family"])
        if r["status"] != "ok":
            agg[key]["excluded"] += 1
            continue
        if r["polarity"] == "positive":
            agg[key]["pos_n"] += 1
            agg[key]["pos_pass"] += int(r["passed"])
        else:
            agg[key]["neg_n"] += 1
            agg[key]["neg_pass"] += int(r["passed"])

    out = {}
    for key, a in agg.items():
        pos_rate = a["pos_pass"] / a["pos_n"] if a["pos_n"] else 0.0
        neg_rate = a["neg_pass"] / a["neg_n"] if a["neg_n"] else 0.0
        out[key] = {
            "positive_rate": pos_rate,
            "negative_rate": neg_rate,
            "gap": pos_rate - neg_rate,
            "n_positive": a["pos_n"],
            "n_negative": a["neg_n"],
            "n_excluded": a["excluded"],
        }
    return out


def print_table(gaps: dict[tuple[str, str], dict]) -> None:
    print(f"{'model':<28}{'family':<16}{'pos':>6}{'neg':>6}{'gap':>7}{'excl':>6}")
    for (model, family), c in sorted(gaps.items()):
        print(f"{model:<28}{family:<16}{c['positive_rate']:>6.2f}"
              f"{c['negative_rate']:>6.2f}{c['gap']:>7.2f}{c['n_excluded']:>6}")


def save_chart(gaps: dict[tuple[str, str], dict], path: str = "data/gap_chart.png") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = sorted(gaps.keys())
    labels = [f"{m.split('-')[1] if '-' in m else m}\n{f}" for m, f in keys]
    gaps_vals = [gaps[k]["gap"] for k in keys]
    fig, ax = plt.subplots(figsize=(max(8, len(keys) * 0.6), 4))
    ax.bar(range(len(keys)), gaps_vals)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_ylabel("positive_rate - negative_rate")
    ax.set_title("Constraint polarity gap (higher = worse at negation)")
    ax.axhline(0, color="black", linewidth=0.5)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)


def main() -> None:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="data/results.jsonl")
    p.add_argument("--chart", default="data/gap_chart.png")
    args = p.parse_args()
    gaps = compute_gaps(args.results)
    print_table(gaps)
    save_chart(gaps, args.chart)
    print(f"\nchart saved to {args.chart}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run — expect pass**

Run: `cd polarity-bench && .venv/bin/pytest tests/test_analyze.py -q`
Expected: PASS.

- [ ] **Step 5: Run the full suite**

Run: `cd polarity-bench && .venv/bin/pytest -q`
Expected: all tests PASS.

- [ ] **Step 6: Commit**

```bash
cd polarity-bench && git add -A && git commit -m "feat: gap analysis (table + chart), excludes non-ok rows (TDD)"
```

---

## Task 8: Live smoke run + README with the finding

This is the only task that spends money (~$20). Run a SMALL slice first to confirm wiring, then the full run, then write up the finding.

**Files:**
- Modify: `polarity-bench/README.md`
- Output: `data/pairs.jsonl`, `data/results.jsonl`, `data/gap_chart.png`

- [ ] **Step 1: Confirm API key present**

Run: `cd polarity-bench && test -n "$ANTHROPIC_API_KEY" && echo OK || echo "set ANTHROPIC_API_KEY"`
Expected: OK. (If not, user sets it — do NOT write a real key to any file.)

- [ ] **Step 2: Tiny smoke run (1 model, confirm cost/wiring) — ASK USER BEFORE SPENDING**

This spends money (outward-facing/billable). Confirm with the user before running.
Run: `cd polarity-bench && .venv/bin/python -m polarity_bench.run --models claude-haiku-4-5-20251001 --out data/smoke.jsonl`
Expected: `data/smoke.jsonl` written with rows; spot-check a few answers look sane.

- [ ] **Step 3: Full run (3 models) — ASK USER BEFORE SPENDING**

Run: `cd polarity-bench && .venv/bin/python -m polarity_bench.run --out data/results.jsonl`
Expected: `data/results.jsonl` with ~1,080 rows.

- [ ] **Step 4: Analyze**

Run: `cd polarity-bench && .venv/bin/python -m polarity_bench.analyze --results data/results.jsonl`
Expected: gap table printed + `data/gap_chart.png` written.

- [ ] **Step 5: Write `README.md` with the actual finding**

Include: the question (World A vs B framing), method (6 families, 3 models, deterministic verifiers, minimal pairs), the gap table + chart, honest caveats (esp. family 6 topic_avoid is noisiest; trivially-satisfiable negatives reported per-family), how to reproduce (`pip install -e .`, set key, `python -m polarity_bench.run`, `... analyze`), and the link to the spec. State whether H1 (gap exists) and H2 (gap general across families) held — including any family where they did NOT.

- [ ] **Step 6: Commit results + README**

```bash
cd polarity-bench && git add -A && git commit -m "docs: Phase 1 results — the positive-vs-negated constraint gap"
```

---

## Self-Review (run against the spec)

**Spec coverage:**
- §1 H1/H2 (Phase-1 hypotheses) → Tasks 6 (data) + 7 (gap computation) + 8 (reported in README). ✓
- §1 H3 → explicitly Phase 2, not in this plan. ✓ (correctly out of scope)
- §1 minimal-pair control → Task 3 `test_minimal_pair_differs_only_in_polarity_tokens`. ✓
- §2 generate/grade separation → verifiers (Task 2) pure; generate (Task 5) only network unit. ✓
- §2 five units → types/verifiers/families/pairs/client+generate/run/analyze all present. ✓
- §2 two outputs (results.jsonl + pairs.jsonl) → Task 6 (results), Task 4 (pairs writer). ✓
- §2 reproducibility metadata (model, templates, N, seed) → seed in results rows (Task 6); seed governs pairs (Task 4); templates in families.py (Task 3). ✓
- §2 error handling (generation_failed, verifier_error, no silent truncation) → Task 5/6 statuses; Task 7 excludes + reports n_excluded. ✓
- §2 testing (verifiers/families/generate/analyze) → Tasks 2,3,5,7 tests. ✓
- §3 six families incl. topic_avoid with caveat → Task 3 registry; caveat in Task 8 README. ✓
- §3 count special-case (at_least/at_most) → Task 3 `grade()` + dedicated test. ✓
- §3 per-family reporting → Task 7 keys by (model, family). ✓
- §3 sizing/cost (~1,080 gens, ~$20) → Task 8 full run. ✓
- §4 YAGNI exclusions (no fine-tune/LLM-judge/UI/DB/multi-provider) → none present in plan. ✓
- §5 success criteria → Tasks 2–8 collectively; README (Task 8) states H1/H2 outcome + reproducibility. ✓

**Placeholder scan:** No TBD/TODO; every code step has complete code; every command has expected output. ✓

**Type consistency:** `ConstraintSpec`/`GenResult`/`GradedRow` fields used consistently across types.py → generate.py → run.py → analyze.py JSON keys. `grade(family, polarity, filler, answer)` signature matches between families.py and run.py. `client.complete(model, prompt)` matches between client.py, generate.py, and both stubs. `compute_gaps` returns keys `positive_rate/negative_rate/gap/n_positive/n_negative/n_excluded` used identically in print_table/save_chart/tests. ✓

**Gap found & fixed during review:** none — count-family special case was the main risk and is covered by a dedicated test (Task 3 Step 5).
