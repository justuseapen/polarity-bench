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
