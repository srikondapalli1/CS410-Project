import pandas as pd

from aspects.data import clean_text
from aspects.preprocess import reviews_to_units, split_clauses, split_sentences


def test_clean_text_removes_html_and_entities():
    assert clean_text("Great sound<br />Bad fit &amp; heavy") == "Great sound. Bad fit & heavy."


def test_clean_text_handles_missing():
    assert clean_text(None) == ""


def test_split_sentences():
    s = split_sentences("Love the bass. They hurt my ears! Would I buy again? Yes.")
    assert s == ["Love the bass.", "They hurt my ears!", "Would I buy again?", "Yes."]


def test_split_clauses_on_but():
    # The multi-aspect case from the proposal: one opinion per clause.
    assert split_clauses("The sound is amazing but they hurt my ears after an hour") == [
        "The sound is amazing", "they hurt my ears after an hour"]


def test_split_clauses_glues_short_pieces():
    # "but meh" is too short to stand alone, so it stays with its clause.
    assert split_clauses("The sound is fine but meh") == ["The sound is fine meh"]


def test_reviews_to_units_drops_tiny_fragments():
    reviews = pd.DataFrame({"review_id": [0], "parent_asin": ["A"], "rating": [5],
                            "text": ["Great. The battery lasts all day; the case is bulky."]})
    units = reviews_to_units(reviews)
    assert units["text"].tolist() == ["The battery lasts all day", "the case is bulky"]
    assert units["unit_id"].tolist() == [0, 1]
