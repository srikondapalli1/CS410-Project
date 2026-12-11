"""Keyword baseline: TF-IDF aspect matching + VADER lexicon sentiment with simple negation."""
import math
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .aspect_defs import KEYWORDS

_TOKEN = re.compile(r"[a-z']+")
NEGATORS = {"not", "no", "never", "don't", "doesn't", "didn't", "isn't", "wasn't",
            "aren't", "won't", "can't", "cannot", "couldn't", "wouldn't", "nothing", "hardly"}
LEX_T = 0.05  # VADER's usual cut-off for calling a compound score positive/negative

_lexicon = None


def lexicon():
    global _lexicon
    if _lexicon is None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        _lexicon = dict(SentimentIntensityAnalyzer().lexicon)
    return _lexicon


def lexicon_score(text, lex=None):
    """Sum of word valences, squashed into [-1, 1] the same way VADER does."""
    lex = lexicon() if lex is None else lex
    toks = _TOKEN.findall(text.lower())
    total = 0.0
    for i, t in enumerate(toks):
        v = lex.get(t)
        if v is None:
            continue
        if any(w in NEGATORS for w in toks[max(0, i - 3):i]):
            v = -v * 0.74  # VADER's negation dampening constant
        total += v
    return total / math.sqrt(total * total + 15)


def lexicon_label(score, t=LEX_T):
    if score > t:
        return "positive"
    if score < -t:
        return "negative"
    return "mixed"


class KeywordAspects:
    """Assign aspects by TF-IDF cosine similarity to keyword lists."""

    def __init__(self, keywords=KEYWORDS):
        self.names = list(keywords)
        self.keyword_docs = [keywords[n] for n in self.names]

    def fit(self, texts):
        # Fit IDF on the real clauses plus the keyword docs, so every keyword
        # is in the vocabulary even if it is rare in this corpus.
        self.vec = TfidfVectorizer(sublinear_tf=True, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z']+\b")
        self.vec.fit(list(texts) + self.keyword_docs)
        self.aspect_vecs = self.vec.transform(self.keyword_docs)
        return self

    def predict(self, texts):
        X = self.vec.transform(list(texts))
        sims = (X @ self.aspect_vecs.T).toarray()
        best = sims.argmax(axis=1)
        top = sims[np.arange(len(best)), best]
        return [self.names[b] if s > 0 else "other" for b, s in zip(best, top)]
