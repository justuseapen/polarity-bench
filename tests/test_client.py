"""Client wiring tests. No network: the SDK is faked via monkeypatch."""
import sys
import types

from polarity_bench.client import AnthropicClient, SYSTEM_PROMPT


class _FakeMessages:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        block = types.SimpleNamespace(type="text", text="answer")
        return types.SimpleNamespace(content=[block])


class _FakeAnthropic:
    last = None

    def __init__(self, api_key=None):
        self.messages = _FakeMessages()
        _FakeAnthropic.last = self


def _install_fake_sdk(monkeypatch):
    """Make `from anthropic import Anthropic` resolve to the fake."""
    fake_mod = types.ModuleType("anthropic")
    fake_mod.Anthropic = _FakeAnthropic
    monkeypatch.setitem(sys.modules, "anthropic", fake_mod)


def test_complete_passes_system_prompt(monkeypatch):
    _install_fake_sdk(monkeypatch)
    client = AnthropicClient(api_key="test-key")
    client.complete("claude-haiku-4-5-20251001", "Write a sentence.")

    sent = _FakeAnthropic.last.messages.calls[0]
    # The chrome-stripping system prompt is a results-affecting constant; assert
    # it actually reaches the API call, not just that it's defined.
    assert sent["system"] == SYSTEM_PROMPT
    assert sent["messages"] == [{"role": "user", "content": "Write a sentence."}]


def test_complete_returns_text(monkeypatch):
    _install_fake_sdk(monkeypatch)
    client = AnthropicClient(api_key="test-key")
    assert client.complete("claude-haiku-4-5-20251001", "hi") == "answer"
