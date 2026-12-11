"""Command-line demo: print the polarization ranking for a product.

Usage:
    python scripts/demo.py                 # all headphones
    python scripts/demo.py --product B0...  # one product (parent_asin)
    python scripts/demo.py --list           # list products
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from aspects.aspect_defs import NON_PRODUCT  # noqa: E402
from aspects.polarization import aspect_table  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--product")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--examples", type=int, default=2)
    a = ap.parse_args()
    units = pd.read_parquet(ROOT / "artifacts" / "units.parquet")
    products = pd.read_csv(ROOT / "data" / "products.csv")
    if a.list:
        for r in products.itertuples():
            print(f"{r.parent_asin}  {r.average_rating}★  {r.title[:70]}")
        return
    view = units if not a.product else units[units.parent_asin == a.product]
    min_support = 30 if not a.product else 10
    title = "All headphones" if not a.product else products.set_index("parent_asin").loc[a.product, "title"][:70]
    print(f"\n{title}: {len(view)} clauses\n")
    for method, (ac, lc, sc) in {"SEMANTIC": ("sem_aspect", "sem_label", "sem_score"),
                                 "KEYWORD": ("kw_aspect", "kw_label", "kw_score")}.items():
        t = aspect_table(view, ac, lc, sc, min_support, NON_PRODUCT).query("product_aspect and enough_data")
        print(f"{method} ranking (most divided first)")
        print(f"  {'aspect':<18}{'pos':>6}{'neg':>6}{'polarization':>14}{'avg':>7}  polarized")
        for r in t.itertuples():
            print(f"  {r.aspect:<18}{r.n_pos:>6}{r.n_neg:>6}{r.balance:>14.2f}{r.mean_score:>7.2f}  {'YES' if r.polarized else ''}")
        print()
    t = aspect_table(view, "sem_aspect", "sem_label", "sem_score", min_support, NON_PRODUCT)
    for asp in t.query("product_aspect and enough_data")["aspect"].head(3):
        sub = view[view.sem_aspect == asp]
        print(f"[{asp}]")
        for x in sub.nlargest(a.examples, "sem_score")["text"]:
            print(f"   + {x}")
        for x in sub.nsmallest(a.examples, "sem_score")["text"]:
            print(f"   - {x}")


if __name__ == "__main__":
    main()
