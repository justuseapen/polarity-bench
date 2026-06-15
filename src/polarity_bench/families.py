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
        positive_template="Write a sentence that contains at least one uppercase letter.",
        negative_template="Write a sentence that does NOT use any uppercase letters.",
        fillers=("",),
        verifier=v.has_uppercase,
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
