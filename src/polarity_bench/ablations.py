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
