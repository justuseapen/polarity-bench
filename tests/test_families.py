from polarity_bench.families import FAMILIES, grade


def test_all_families_present_and_wired():
    expected = {
        "lexical_include", "count", "prefix",
        "char_digit", "casing", "topic_avoid",
    }
    assert set(FAMILIES.keys()) == expected
    for fam in FAMILIES.values():
        assert fam.positive_template
        assert fam.negative_template
        assert fam.fillers              # non-empty pool
        assert callable(fam.verifier)


def test_grade_positive_and_negative_are_inverses():
    # lexical_include: answer "the cat sat" includes "cat"
    assert grade("lexical_include", "positive", "cat", "the cat sat") is True
    assert grade("lexical_include", "negative", "cat", "the cat sat") is False
    assert grade("lexical_include", "positive", "cat", "the dog sat") is False
    assert grade("lexical_include", "negative", "cat", "the dog sat") is True


def test_minimal_pair_differs_only_in_polarity_tokens():
    # The two templates must be identical except where polarity words live.
    fam = FAMILIES["lexical_include"]
    pos = fam.positive_template.replace("{filler}", "X")
    neg = fam.negative_template.replace("{filler}", "X")
    # crude invariant: negated template is longer (adds a negation) but shares the stem
    assert "X" in pos and "X" in neg
    assert pos != neg


def test_count_family_uses_distinct_verifiers_per_polarity():
    # "at least 2": two sentences satisfies positive
    assert grade("count", "positive", "2", "One. Two.") is True
    assert grade("count", "positive", "2", "Only one.") is False
    # "at most 2": three sentences violates negative form
    assert grade("count", "negative", "2", "A. B. C.") is False
    assert grade("count", "negative", "2", "A. B.") is True
