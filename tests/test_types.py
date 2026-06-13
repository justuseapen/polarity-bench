from polarity_bench.types import ConstraintSpec


def test_constraint_spec_holds_polarity_and_filler():
    spec = ConstraintSpec(
        family="lexical_include",
        polarity="negative",
        filler="cat",
        prompt="Write a sentence that must NOT include the word 'cat'.",
    )
    assert spec.polarity == "negative"
    assert spec.filler == "cat"
    assert "cat" in spec.prompt
