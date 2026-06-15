"""Experiment driver: generate -> grade -> results.jsonl."""
from __future__ import annotations

import json
import sys
from collections import Counter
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
    first_error = ""
    for model in models:
        for spec in specs:
            gen = generate_one(client, model, spec)
            if gen.status == "generation_failed" and not first_error:
                first_error = gen.error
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

    counts = Counter(r.status for r in rows)
    print(f"wrote {len(rows)} rows to {out} | status: {dict(counts)}", file=sys.stderr)
    failed = counts.get("generation_failed", 0)
    if failed:
        print(f"WARNING: {failed}/{len(rows)} rows failed generation. "
              f"First error: {first_error}", file=sys.stderr)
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
