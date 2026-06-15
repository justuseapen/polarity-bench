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


def has_uppercase(filler: str, answer: str) -> bool:
    """True iff answer contains at least one uppercase letter. `filler` unused.

    POSITIVE form of the casing family. The negated form ("no uppercase") is the
    genuine logical inverse, so it is graded by inverting this check. (An earlier
    'write entirely in lowercase' positive was logically equivalent to its own
    negation, not its opposite — see design spec.)
    """
    return any(c.isupper() for c in answer)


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
