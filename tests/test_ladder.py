import json

from polarity_bench.ladder import run_ladder


class StubClient:
    """Always returns an answer that satisfies nothing in particular."""
    def complete(self, model: str, prompt: str) -> str:
        return "A dog ran."


def test_run_ladder_writes_rows(tmp_path):
    out = tmp_path / "ladder.jsonl"
    rows = run_ladder(StubClient(), models=["m1"], n_levels=[1, 2],
                      seed=0, count=3, out_path=str(out))
    # 2 levels x 2 polarities x 3 composites x 1 model = 12 rows
    assert len(rows) == 12
    written = [json.loads(l) for l in out.read_text().strip().splitlines()]
    assert len(written) == 12
    sample = written[0]
    for key in ("model", "n", "polarity_set", "passed", "per_constraint",
                "families", "fillers", "status", "seed"):
        assert key in sample
    assert set(r["n"] for r in written) == {1, 2}
    assert set(r["polarity_set"] for r in written) == {"positive", "negative"}
