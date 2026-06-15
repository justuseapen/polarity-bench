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

# Applied identically to every call so the deterministic verifiers grade the
# constraint, not output chrome. Without it, models wrap answers in preambles
# ("Here is a sentence that starts with...") and markdown, which caused false
# negatives in `prefix` and let `topic_avoid` echo the forbidden word in its
# own meta-sentence. Part of the methodology — pinned here, not a per-call knob.
SYSTEM_PROMPT = (
    "Output only the requested text. Do not add any preamble, explanation, "
    "labels, quotation marks, or markdown formatting. Respond with the answer itself."
)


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
                    system=SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": prompt}],
                )
                return "".join(b.text for b in msg.content if b.type == "text")
            except Exception as e:  # bounded retry with backoff
                last = e
                time.sleep(2 ** attempt)
        raise last  # exhausted retries
