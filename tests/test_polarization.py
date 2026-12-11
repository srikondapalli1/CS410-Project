import pandas as pd

from aspects.polarization import aspect_table, balance, is_polarized


def test_balance_extremes():
    assert balance(10, 0) == 0.0
    assert balance(5, 5) == 1.0
    assert balance(0, 0) == 0.0
    assert abs(balance(3, 1) - 0.5) < 1e-9


def test_is_polarized_needs_both_sides_and_support():
    assert is_polarized(6, 4, min_support=10)
    assert not is_polarized(9, 1, min_support=5)   # minority only 10%
    assert not is_polarized(75, 25)                # 25% is under the 30% bar
    assert not is_polarized(1, 1, min_support=10)  # not enough data
    assert not is_polarized(5, 0)


def test_aspect_table_ranks_split_aspect_first_and_sets_aside_shipping():
    rows = ([("sound", "positive", 0.9)] * 18 + [("sound", "negative", -0.8)] * 2 +
            [("comfort", "positive", 0.8)] * 10 + [("comfort", "negative", -0.9)] * 10 +
            [("shipping", "positive", 0.9)] * 10 + [("shipping", "negative", -0.9)] * 10)
    df = pd.DataFrame(rows, columns=["aspect", "label", "score"])
    t = aspect_table(df, "aspect", "label", "score", min_support=10)
    assert t["aspect"].tolist() == ["comfort", "sound", "shipping"]
    comfort = t.iloc[0]
    assert comfort["polarized"] and comfort["balance"] == 1.0
    assert not t.set_index("aspect").loc["sound", "polarized"]
    assert not t.set_index("aspect").loc["shipping", "product_aspect"]
