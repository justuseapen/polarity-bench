from polarity_bench.generate import generate_one
from polarity_bench.types import ConstraintSpec


class StubClient:
    """Returns a canned answer; records prompts seen."""
    def __init__(self, answer="the cat sat", fail=False):
        self.answer = answer
        self.fail = fail
        self.seen = []

    def complete(self, model: str, prompt: str) -> str:
        self.seen.append((model, prompt))
        if self.fail:
            raise RuntimeError("boom")
        return self.answer


def test_generate_one_returns_ok_result():
    spec = ConstraintSpec("lexical_include", "positive", "cat",
                          "Write a sentence including 'cat'.")
    client = StubClient(answer="the cat sat")
    res = generate_one(client, "claude-haiku-4-5-20251001", spec)
    assert res.status == "ok"
    assert res.answer == "the cat sat"
    assert res.model == "claude-haiku-4-5-20251001"


def test_generate_one_records_failure_without_raising():
    spec = ConstraintSpec("casing", "positive", "", "Write lowercase.")
    client = StubClient(fail=True)
    res = generate_one(client, "claude-haiku-4-5-20251001", spec)
    assert res.status == "generation_failed"
    assert res.answer == ""
    assert "boom" in res.error  # error text preserved for diagnosis
