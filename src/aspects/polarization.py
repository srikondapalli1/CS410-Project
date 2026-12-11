"""Polarization score per aspect: 1 - |pos - neg| / (pos + neg)."""
import pandas as pd

POLARIZED_MINORITY = 0.3  # the smaller side must be at least 30% of opinions


def balance(pos, neg):
    total = pos + neg
    if total == 0:
        return 0.0
    return 1.0 - abs(pos - neg) / total


def is_polarized(pos, neg, min_support=1, minority=POLARIZED_MINORITY):
    """True when both sides are present and the smaller side is not tiny."""
    total = pos + neg
    if total < min_support or pos == 0 or neg == 0:
        return False
    return min(pos, neg) / total >= minority


def aspect_table(df, aspect_col, label_col, score_col=None, min_support=10,
                 exclude=("shipping", "general", "other")):
    """Summarize each aspect and sort by polarization.

    df has one row per clause. Returns a DataFrame with counts, shares, the
    mean score, the balance, and a polarized flag. Aspects in `exclude` are
    kept in the table but marked, so the UI can show them separately
    ("arrived late" should not be ranked as a headphone property).
    """
    rows = []
    for aspect, g in df.groupby(aspect_col):
        pos = int((g[label_col] == "positive").sum())
        neg = int((g[label_col] == "negative").sum())
        n = len(g)
        rows.append({
            "aspect": aspect,
            "n_clauses": n,
            "n_pos": pos,
            "n_neg": neg,
            "pos_share": pos / max(pos + neg, 1),
            "neg_share": neg / max(pos + neg, 1),
            "mean_score": float(g[score_col].mean()) if score_col else None,
            "std_score": float(g[score_col].std()) if score_col and n > 1 else None,
            "balance": balance(pos, neg),
            "polarized": is_polarized(pos, neg, min_support),
            "enough_data": (pos + neg) >= min_support,
            "product_aspect": aspect not in exclude,
        })
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    # Rank: product aspects with enough data first, then by balance, then by
    # volume so a 50/50 split on 300 clauses beats one on 12.
    t = t.sort_values(["product_aspect", "enough_data", "balance", "n_clauses"],
                      ascending=[False, False, False, False]).reset_index(drop=True)
    return t
