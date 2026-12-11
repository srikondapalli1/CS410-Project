import pandas as pd

from aspects.evaluate import evaluate


def test_evaluate_on_tiny_frame():
    labels = pd.DataFrame({
        "unit_id": [0, 1, 2, 3], "text": ["a", "b", "c", "d"],
        "aspect": ["comfort", "comfort", "sound", "other"],
        "sentiment": ["positive", "negative", "positive", "mixed"]})
    units = pd.DataFrame({
        "unit_id": [0, 1, 2, 3], "text": ["a", "b", "c", "d"],
        "sem_eval_aspect": ["comfort", "comfort", "sound", "other"],
        "kw_eval_aspect": ["comfort", "other", "sound", "other"],
        "sem_label": ["positive", "negative", "positive", "mixed"],
        "kw_label": ["positive", "mixed", "positive", "positive"]})
    res, _ = evaluate(labels, units)
    assert res["semantic"]["aspect"]["accuracy"] == 1.0
    assert res["keyword"]["aspect"]["accuracy"] == 0.75
    assert res["semantic"]["opinion_recovery"]["comfort"] == {"positive": "1/1", "negative": "1/1"}
    assert res["keyword"]["opinion_recovery"]["comfort"] == {"positive": "1/1", "negative": "0/1"}
    assert res["disagreements"]["semantic_right_keyword_wrong"] == 1


def test_evaluate_rejects_mismatched_text():
    labels = pd.DataFrame({"unit_id": [0], "text": ["x"], "aspect": ["sound"], "sentiment": ["positive"]})
    units = pd.DataFrame({"unit_id": [0], "text": ["y"], "sem_eval_aspect": ["sound"],
                          "kw_eval_aspect": ["sound"], "sem_label": ["positive"], "kw_label": ["positive"]})
    try:
        evaluate(labels, units)
        assert False, "should have raised"
    except ValueError:
        pass
