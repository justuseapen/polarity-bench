# tests/test_ablations.py
import json

from polarity_bench.ablations import build_depth, build_distractor, build_length, run_ablations


def test_build_depth_levels_increase():
    specs = build_depth(filler="cat")
    # depth 1..4, each a single negated lexical_include phrased differently
    assert len(specs) == 4
    assert all(s["axis"] == "depth" for s in specs)
    assert all(s["family"] == "lexical_include" for s in specs)
    assert [s["level"] for s in specs] == [1, 2, 3, 4]
    # all forbid the same word
    assert all("cat" in s["prompt"] for s in specs)


def test_build_distractor_uses_central_fillers():
    specs = build_distractor()
    assert all(s["axis"] == "distractor" for s in specs)
    assert all(s["family"] == "topic_avoid" for s in specs)
    # each pairs a banned topic with a context that pulls toward it
    assert any("Eiffel" in s["prompt"] or "Paris" in s["prompt"] for s in specs)


def test_build_length_levels_increase():
    specs = build_length(filler="window")
    lengths = [s["level"] for s in specs]
    assert lengths == sorted(lengths) and len(set(lengths)) == len(lengths)
    assert all(s["axis"] == "length" for s in specs)


class StubClient:
    def complete(self, model: str, prompt: str) -> str:
        return "A dog ran across the field."


def test_run_ablations_writes_rows(tmp_path):
    out = tmp_path / "abl.jsonl"
    rows = run_ablations(StubClient(), model="m1", out_path=str(out))
    written = [json.loads(l) for l in out.read_text().strip().splitlines()]
    assert len(written) == len(rows) > 0
    for key in ("axis", "level", "family", "passed", "status", "prompt"):
        assert key in written[0]
    assert {"depth", "distractor", "length"} <= set(r["axis"] for r in written)
