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
