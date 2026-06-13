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
                    messages=[{"role": "user", "content": prompt}],
                )
                return "".join(b.text for b in msg.content if b.type == "text")
            except Exception as e:  # bounded retry with backoff
                last = e
                time.sleep(2 ** attempt)
        raise last  # exhausted retries
