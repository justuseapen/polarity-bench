import json
from pathlib import Path

from polarity_bench.run import run_experiment


class StubClient:
    def complete(self, model, prompt):
        # Always returns text containing "cat" and one sentence.
        return "the cat sat."


def test_run_experiment_writes_graded_rows(tmp_path):
    out = tmp_path / "results.jsonl"
    rows = run_experiment(StubClient(), models=["m1"], seed=0, out_path=out)
    assert out.exists()
    lines = out.read_text().strip().splitlines()
    assert len(lines) == len(rows)
    first = json.loads(lines[0])
    for key in ("family", "polarity", "filler", "model", "passed", "status"):
        assert key in first
    # at least one positive lexical_include row passed (answer contains "cat")
    li_pos = [r for r in rows
              if r.family == "lexical_include" and r.polarity == "positive"]
    assert any(r.passed for r in li_pos)
