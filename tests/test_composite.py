from polarity_bench.composite import build_composite_pairs, render_prompt


def test_build_pairs_are_minimal_pairs():
    pos, neg = build_composite_pairs(n=3, seed=0, count=5)
    assert len(pos) == 5 and len(neg) == 5
    # Each composite has exactly n sub-constraints, all distinct families.
    for spec in pos + neg:
        assert len(spec.subs) == 3
        fams = [s.family for s in spec.subs]
        assert len(set(fams)) == 3        # no family repeated within a composite
    # Minimal-pair invariant: positive[i] and negated[i] share family+filler draw,
    # differing only in polarity.
    for p, n in zip(pos, neg):
        assert [(s.family, s.filler) for s in p.subs] == [(s.family, s.filler) for s in n.subs]
        assert all(s.polarity == "positive" for s in p.subs)
        assert all(s.polarity == "negative" for s in n.subs)


def test_build_pairs_is_deterministic():
    a, _ = build_composite_pairs(n=2, seed=7, count=4)
    b, _ = build_composite_pairs(n=2, seed=7, count=4)
    assert [(s.family, s.filler) for spec in a for s in spec.subs] == \
           [(s.family, s.filler) for spec in b for s in spec.subs]
