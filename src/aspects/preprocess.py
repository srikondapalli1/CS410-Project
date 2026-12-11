"""Sentence splitting, then clause splitting on contrast words (but, however, ...)."""
import re

import pandas as pd

# Split after . ! ? when followed by space and a capital letter, digit or quote.
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
# Contrast markers. "though" and "although" are handled at the start of a clause too.
_CLAUSE_SPLIT = re.compile(
    r"\s*(?:;|,?\s+\bbut\b\s+|,?\s+\bhowever\b,?\s+|,?\s+\balthough\b\s+|"
    r",?\s+\bthough\b\s+|,?\s+\byet\b\s+|,?\s+\bwhereas\b\s+|,?\s+\bexcept\b\s+)",
    flags=re.I,
)


def split_sentences(text):
    """Regex sentence splitter. Good enough for review text and has no model download."""
    if not text:
        return []
    parts = _SENT_SPLIT.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


def split_clauses(sentence, min_tokens=3):
    """Split a sentence on contrast markers, keeping pieces with enough words.

    If a piece is too short to stand on its own (like "but meh"), it gets
    glued back onto the previous clause so the opinion is not lost.
    """
    pieces = [p.strip(" ,.") for p in _CLAUSE_SPLIT.split(sentence) if p and p.strip(" ,.")]
    out = []
    for p in pieces:
        if out and len(p.split()) < min_tokens:
            out[-1] = out[-1] + " " + p
        else:
            out.append(p)
    if out and len(out[0].split()) < min_tokens and len(out) > 1:
        out[1] = out[0] + " " + out[1]
        out = out[1:]
    return out


def reviews_to_units(reviews, min_tokens=3, max_tokens=60):
    """Turn a reviews DataFrame into one row per clause ("unit").

    Very long units are usually run-on rants without punctuation; they are
    kept but cut at max_tokens so they do not dominate the embedding.
    """
    rows = []
    for r in reviews.itertuples(index=False):
        for s_idx, sent in enumerate(split_sentences(r.text)):
            for c_idx, clause in enumerate(split_clauses(sent, min_tokens)):
                toks = clause.split()
                if len(toks) < min_tokens:
                    continue
                rows.append({
                    "review_id": r.review_id,
                    "parent_asin": r.parent_asin,
                    "rating": r.rating,
                    "sent_idx": s_idx,
                    "clause_idx": c_idx,
                    "text": " ".join(toks[:max_tokens]),
                    "full_sentence": sent,
                })
    units = pd.DataFrame(rows)
    units["unit_id"] = range(len(units))
    return units
