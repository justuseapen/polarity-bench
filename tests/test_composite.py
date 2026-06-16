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
from polarity_bench.composite import grade_composite, build_composite_pairs


def test_grade_composite_all_or_nothing():
    pos, neg = build_composite_pairs(n=2, seed=0, count=1)
    spec = pos[0]
    # Build an answer that satisfies BOTH positive sub-constraints, then one that breaks one.
    # We don't know the exact families drawn, so test the logic via a hand-built spec instead.
    from polarity_bench.composite import CompositeSpec, SubConstraint
    s = CompositeSpec(
        n=2, polarity_set="positive",
        subs=(SubConstraint("lexical_include", "positive", "cat"),
              SubConstraint("char_digit", "positive", "")),
        prompt="(ignored by grader)",
    )
    passed, per = grade_composite(s, "The cat saw 3 birds.")   # has 'cat' AND a digit
    assert passed is True
    assert per == [True, True]

    passed2, per2 = grade_composite(s, "The cat sat quietly.")  # 'cat' yes, digit no
    assert passed2 is False
    assert per2 == [True, False]


def test_grade_composite_negated():
    from polarity_bench.composite import CompositeSpec, SubConstraint
    s = CompositeSpec(
        n=2, polarity_set="negative",
        subs=(SubConstraint("lexical_include", "negative", "cat"),
              SubConstraint("char_digit", "negative", "")),
        prompt="(ignored)",
    )
    # No 'cat', no digit -> both negated constraints satisfied.
    passed, per = grade_composite(s, "A dog ran across the field.")
    assert passed is True and per == [True, True]
    # Contains 'cat' -> first negated constraint violated.
    passed2, per2 = grade_composite(s, "A cat ran across the field.")
    assert passed2 is False and per2 == [False, True]
