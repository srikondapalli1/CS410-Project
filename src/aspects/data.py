"""Loading and cleaning the headphone reviews."""
import html
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REVIEWS_PATH = ROOT / "data" / "headphones_reviews.csv.gz"
PRODUCTS_PATH = ROOT / "data" / "products.csv"

_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")


def clean_text(text):
    """Strip HTML and odd whitespace from one review.

    Amazon review text has <br /> tags and HTML entities like &#34; mixed in.
    A <br> usually separates thoughts, so it becomes a sentence break
    instead of just deleting it.
    """
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<br\s*/?>", ". ", text, flags=re.I)
    text = _TAG.sub(" ", text)
    text = html.unescape(text)
    text = _WS.sub(" ", text).strip()
    # "..  " artifacts from the <br> replacement
    text = re.sub(r"(\.\s*){2,}", ". ", text)
    return text.strip(" .") + ("." if text and text[-1] not in ".!?" else "")


def load_products(path=PRODUCTS_PATH):
    df = pd.read_csv(path)
    # Short display names so the UI is readable; full titles are very long.
    df["short_title"] = df["title"].str.slice(0, 70)
    return df


def load_reviews(path=REVIEWS_PATH, min_words=3):
    """Load reviews, clean the text, and drop empties and duplicates."""
    df = pd.read_csv(path)
    df["text"] = df["text"].map(clean_text)
    df = df[df["text"].str.split().str.len() >= min_words]
    # Some reviews are posted twice (same text, same product). Keep one.
    df = df.drop_duplicates(subset=["parent_asin", "text"])
    df = df.reset_index(drop=True)
    df["review_id"] = df.index
    return df
