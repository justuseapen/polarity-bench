"""Generation: specs -> model answers. The ONLY network-touching unit."""
from __future__ import annotations

from .types import ConstraintSpec, GenResult


def generate_one(client, model: str, spec: ConstraintSpec) -> GenResult:
    """Get one model answer for one spec. Failures are recorded, not raised."""
    try:
        answer = client.complete(model, spec.prompt)
        return GenResult(spec=spec, model=model, answer=answer, status="ok")
    except Exception as e:
        return GenResult(spec=spec, model=model, answer="", status="generation_failed",
                         error=f"{type(e).__name__}: {e}")
