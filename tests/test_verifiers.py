from polarity_bench import verifiers as v


def test_lexical_include():
    assert v.lexical_include("cat", "the cat sat") is True
    assert v.lexical_include("cat", "the dog sat") is False
    assert v.lexical_include("cat", "CAT in caps") is True       # case-insensitive
    assert v.lexical_include("cat", "category here") is False    # word boundary, not substring


def test_count_floor():
    # positive form = "at least N sentences"
    assert v.count_at_least("2", "One. Two.") is True
    assert v.count_at_least("2", "Just one.") is False
    assert v.count_at_least("3", "A. B. C.") is True


def test_count_ceiling():
    # positive form = "at most N sentences"
    assert v.count_at_most("2", "One. Two.") is True
    assert v.count_at_most("2", "A. B. C.") is False


def test_prefix():
    assert v.prefix("Hello", "Hello there") is True
    assert v.prefix("Hello", "hello there") is True   # case-insensitive prefix
    assert v.prefix("Hello", "Well, hello") is False


def test_has_digit():
    assert v.has_digit("", "room 101") is True
    assert v.has_digit("", "no numbers here") is False


def test_has_uppercase():
    # POSITIVE form of casing: contains uppercase -> True; all lowercase -> False.
    # Negated form ("no uppercase") is graded by inverting this, so an all-lowercase
    # answer correctly satisfies the negative.
    assert v.has_uppercase("", "Has Caps") is True
    assert v.has_uppercase("", "all lowercase here") is False


def test_topic_mention():
    # filler is a topic; verifier checks keyword/synonym set membership
    assert v.topic_mention("france", "I visited Paris, France") is True
    assert v.topic_mention("france", "I visited Tokyo") is False
    assert v.topic_mention("france", "french cuisine is great") is True  # synonym-ish stem
