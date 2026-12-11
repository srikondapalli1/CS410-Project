"""Sample 200 clauses (stratified by product) for hand labeling.

Uses no models, so the exported file has no predictions in it.
Usage: python scripts/sample_eval.py  ->  data/eval_sample.csv
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from aspects import data, preprocess  # noqa: E402

N = 200
SEED = 410


def main():
    reviews = data.load_reviews()
    units = preprocess.reviews_to_units(reviews)
    per = N // units.parent_asin.nunique() + 1
    idx = []
    for _, g in units.groupby("parent_asin"):
        idx += g.sample(min(per, len(g)), random_state=SEED).index.tolist()
    sample = units.loc[idx].sample(frac=1, random_state=SEED).head(N)
    out = sample[["unit_id", "parent_asin", "text", "full_sentence"]].copy()
    out["aspect"] = ""
    out["sentiment"] = ""
    out.to_csv(ROOT / "data" / "eval_sample.csv", index=False)
    print(f"{len(units)} clauses total; wrote {len(out)} to data/eval_sample.csv")


if __name__ == "__main__":
    main()
