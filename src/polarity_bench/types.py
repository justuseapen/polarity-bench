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
    error: str = ""      # exception text when status == "generation_failed"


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
