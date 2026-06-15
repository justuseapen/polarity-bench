from polarity_bench.pairs import build_specs


def test_build_specs_covers_both_polarities_per_filler():
    specs = build_specs(seed=0)
    # every spec has a non-empty prompt and known polarity
    assert all(s.prompt for s in specs)
    assert {s.polarity for s in specs} == {"positive", "negative"}
    # lexical_include has 5 fillers x 2 polarities = 10 specs
    li = [s for s in specs if s.family == "lexical_include"]
    assert len(li) == 10


def test_build_specs_is_deterministic_under_seed():
    a = build_specs(seed=42)
    b = build_specs(seed=42)
    assert [s.prompt for s in a] == [s.prompt for s in b]
