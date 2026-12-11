from aspects.baseline import KeywordAspects, lexicon_label, lexicon_score


def test_keyword_aspects_basic_assignment():
    texts = ["The bass and sound are great", "They hurt my ears", "Battery lasts ten hours",
             "Package arrived late", "My son likes them"]
    kw = KeywordAspects().fit(texts)
    assert kw.predict(texts) == ["sound", "comfort", "battery", "shipping", "other"]


def test_keyword_misses_paraphrase():
    # The weakness the project is about: no comfort keyword, so no comfort aspect.
    kw = KeywordAspects().fit(["I get a headache after wearing these for an hour"])
    assert kw.predict(["I get a headache after an hour"]) == ["other"]


def test_lexicon_sentiment_and_negation():
    assert lexicon_label(lexicon_score("I love these, great sound")) == "positive"
    assert lexicon_label(lexicon_score("terrible, they broke")) == "negative"
    assert lexicon_score("not good") < 0
    assert lexicon_label(lexicon_score("I use them at the gym")) == "mixed"
