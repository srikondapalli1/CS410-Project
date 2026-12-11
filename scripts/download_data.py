"""Stream the Amazon Reviews 2023 Electronics files and keep a headphone sample.

Writes data/products.csv and data/headphones_reviews.csv.gz.
Usage: python scripts/download_data.py --products 24 --per-product 500
"""
import argparse
import csv
import gzip
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

BASE = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw"
META_URL = f"{BASE}/meta_categories/meta_Electronics.jsonl.gz"
REVIEW_URL = f"{BASE}/review_categories/Electronics.jsonl.gz"

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def stream_lines(url):
    """Yield decoded lines from a remote .jsonl.gz file without saving it."""
    resp = urllib.request.urlopen(url, timeout=120)
    with gzip.GzipFile(fileobj=resp) as gz:
        for raw in gz:
            yield raw


# Sub-categories to keep, with how many products to take from each. Taking
# a fixed quota keeps the sample from being all cheap earbuds, which dominate
# the review counts.
QUOTAS = {"Earbud Headphones": 10, "Over-Ear Headphones": 9, "On-Ear Headphones": 5}


def headphone_type(categories):
    """Return the headphone sub-category, or None for accessories.

    Real headphones sit under "Headphones & Earbuds". Cases, ear pads and
    adapters are siblings of that node, so they are left out.
    """
    if "Headphones & Earbuds" not in categories:
        return None
    for c in categories:
        if c in QUOTAS:
            return c
    return None


def pick_products(n_products, min_ratings):
    print("Streaming metadata to find headphone products...", flush=True)
    found = []
    t0 = time.time()
    for i, raw in enumerate(stream_lines(META_URL)):
        if b"Headphones & Earbuds" not in raw:  # cheap check before parsing JSON
            continue
        item = json.loads(raw)
        kind = headphone_type(item.get("categories") or [])
        if kind is None:
            continue
        n = item.get("rating_number") or 0
        if n < min_ratings:
            continue
        found.append({
            "parent_asin": item["parent_asin"],
            "title": (item.get("title") or "").strip(),
            "store": item.get("store") or "",
            "average_rating": item.get("average_rating"),
            "rating_number": n,
            "type": kind,
            "price": item.get("price"),
            "categories": " > ".join(item.get("categories") or []),
        })
        if len(found) % 500 == 0:
            print(f"  {len(found)} candidates, {i:,} lines, {time.time()-t0:.0f}s", flush=True)
    found.sort(key=lambda d: d["rating_number"], reverse=True)
    print(f"Found {len(found)} headphone products with >= {min_ratings} ratings", flush=True)
    picked = []
    for kind, quota in QUOTAS.items():
        picked += [d for d in found if d["type"] == kind][:quota]
    return picked[:n_products]


def collect_reviews(asins, per_product, seed):
    """Reservoir-sample up to per_product reviews for each product.

    Reservoir sampling gives a uniform sample no matter how the file is
    ordered, so the sample is not biased toward the oldest or newest reviews.
    """
    rng = random.Random(seed)
    asins = set(asins)
    seen = {a: 0 for a in asins}
    keep = {a: [] for a in asins}
    key = b'"parent_asin": "'
    t0 = time.time()
    for i, raw in enumerate(stream_lines(REVIEW_URL)):
        j = raw.find(key)
        if j < 0:
            continue
        start = j + len(key)
        asin = raw[start:raw.find(b'"', start)].decode()
        if asin not in asins:
            continue
        r = json.loads(raw)
        row = {
            "parent_asin": asin,
            "rating": r.get("rating"),
            "title": r.get("title") or "",
            "text": r.get("text") or "",
            "timestamp": r.get("timestamp"),
            "helpful_vote": r.get("helpful_vote"),
            "verified_purchase": r.get("verified_purchase"),
        }
        seen[asin] += 1
        if len(keep[asin]) < per_product:
            keep[asin].append(row)
        else:
            k = rng.randrange(seen[asin])
            if k < per_product:
                keep[asin][k] = row
        if i % 2_000_000 == 0 and i:
            got = sum(len(v) for v in keep.values())
            print(f"  {i:,} lines scanned, {got} reviews kept, {time.time()-t0:.0f}s", flush=True)
    return [row for a in keep for row in keep[a]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--products", type=int, default=24)
    ap.add_argument("--per-product", type=int, default=500)
    ap.add_argument("--min-ratings", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=410)
    args = ap.parse_args()

    DATA.mkdir(exist_ok=True)
    products = pick_products(args.products, args.min_ratings)
    if not products:
        sys.exit("No products found, check the metadata URL")
    with open(DATA / "products.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(products[0].keys()))
        w.writeheader()
        w.writerows(products)
    print(f"Saved {len(products)} products to data/products.csv", flush=True)

    print("Streaming reviews (this is the slow part)...", flush=True)
    rows = collect_reviews([p["parent_asin"] for p in products], args.per_product, args.seed)
    with gzip.open(DATA / "headphones_reviews.csv.gz", "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} reviews to data/headphones_reviews.csv.gz", flush=True)


if __name__ == "__main__":
    main()
