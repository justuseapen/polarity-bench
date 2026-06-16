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
