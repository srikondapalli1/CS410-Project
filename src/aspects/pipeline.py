"""End-to-end pipeline: reviews -> clauses -> embeddings -> clusters -> aspects.

Each expensive step (embeddings, sentiment) is cached in artifacts/ so the
app and the evaluation can reuse results without recomputing.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import baseline, cluster, data, preprocess
from .aspect_defs import TO_EVAL

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:6.0f}s] {msg}", flush=True)


def _cached(path, n, compute):
    """Load a cached array if it matches the number of rows, else compute it."""
    if path.exists():
        arr = np.load(path)
        if len(arr) == n:
            log(f"loaded cache {path.name}")
            return arr
    arr = compute()
    np.save(path, arr)
    return arr


def assign_semantic(units, emb, embed_fn, min_cluster_size=40, min_samples=10,
                    noise_threshold=0.5, name_threshold=0.3, seed=410):
    """Cluster embeddings and give every unit a cluster id and an aspect name."""
    log("UMAP reduction")
    low = cluster.reduce(emb, seed=seed)
    log("HDBSCAN clustering")
    raw = cluster.hdbscan_labels(low, min_cluster_size, min_samples)
    log(f"{len(set(raw)) - (1 if -1 in raw else 0)} clusters, {np.mean(raw == -1):.0%} noise")
    labels = cluster.reassign_noise(emb, raw, noise_threshold)
    log(f"after reattaching close noise points: {np.mean(labels == -1):.0%} noise")

    ids, cents = cluster.centroids(emb, labels)
    proto_names, protos = cluster.aspect_prototypes(embed_fn)
    names, sims = cluster.name_clusters(cents, proto_names, protos, name_threshold)
    keywords = cluster.ctfidf_keywords(units["text"].tolist(), labels)

    id2name = dict(zip(ids, names))
    units = units.copy()
    units["cluster"] = labels
    units["cluster_raw"] = raw
    units["sem_aspect"] = [id2name.get(c, "other") for c in labels]

    info = []
    for cid, name, sim in zip(ids, names, sims):
        members = units[units.cluster == cid]
        info.append({
            "cluster": int(cid), "aspect": name, "name_similarity": round(float(sim), 3),
            "size": int(len(members)), "keywords": keywords.get(cid, []),
            "examples": members["text"].head(5).tolist(),
        })
    return units, info


def run(min_cluster_size=40, min_samples=10, limit=None):
    ART.mkdir(exist_ok=True)
    log("loading reviews")
    reviews = data.load_reviews()
    products = data.load_products()
    if limit:
        reviews = reviews.head(limit)
    log(f"{len(reviews)} reviews for {reviews.parent_asin.nunique()} products")

    units = preprocess.reviews_to_units(reviews)
    log(f"{len(units)} clauses after sentence and clause splitting")

    from . import embed, sentiment
    emb = _cached(ART / "embeddings.npy", len(units),
                  lambda: embed.embed(units["text"].tolist(), show_progress=True))
    log("embeddings ready")

    units, info = assign_semantic(units, emb, embed.embed, min_cluster_size, min_samples)

    log("transformer sentiment")
    scores = _cached(ART / "sentiment.npy", len(units),
                     lambda: sentiment.score(units["text"].tolist(), progress=True))
    units["sem_score"] = scores
    units["sem_label"] = [sentiment.score_to_label(s) for s in scores]

    log("keyword baseline")
    kw = baseline.KeywordAspects().fit(units["text"])
    units["kw_aspect"] = kw.predict(units["text"])
    lex = baseline.lexicon()
    units["kw_score"] = [baseline.lexicon_score(t, lex) for t in units["text"]]
    units["kw_label"] = [baseline.lexicon_label(s) for s in units["kw_score"]]

    units["sem_eval_aspect"] = units["sem_aspect"].map(TO_EVAL)
    units["kw_eval_aspect"] = units["kw_aspect"].map(TO_EVAL)
    units = units.merge(products[["parent_asin", "short_title", "type"]], on="parent_asin", how="left")

    units.to_parquet(ART / "units.parquet", index=False)
    with open(ART / "clusters.json", "w") as f:
        json.dump(info, f, indent=1)
    log(f"saved {len(units)} clauses and {len(info)} clusters to artifacts/")
    return units, info
