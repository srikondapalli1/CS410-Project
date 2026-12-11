"""UMAP + HDBSCAN clustering of clause embeddings, noise reassignment, c-TF-IDF, naming."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from .aspect_defs import SEED_PHRASES


def reduce(embeddings, n_components=5, n_neighbors=15, seed=410):
    import umap  # heavy import, keep lazy
    reducer = umap.UMAP(n_components=n_components, n_neighbors=n_neighbors, min_dist=0.0,
                        metric="cosine", random_state=seed)
    return reducer.fit_transform(embeddings)


def hdbscan_labels(points, min_cluster_size=40, min_samples=10):
    from sklearn.cluster import HDBSCAN
    return HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples).fit_predict(points)


def centroids(embeddings, labels):
    """Mean embedding per cluster, re-normalized so dot product is cosine."""
    ids = sorted(c for c in set(labels) if c != -1)
    cents = np.vstack([embeddings[labels == c].mean(axis=0) for c in ids])
    cents /= np.linalg.norm(cents, axis=1, keepdims=True)
    return ids, cents


def reassign_noise(embeddings, labels, threshold=0.5):
    """Attach noise points to the nearest centroid if cosine >= threshold."""
    labels = labels.copy()
    ids, cents = centroids(embeddings, labels)
    noise = np.where(labels == -1)[0]
    if len(noise) == 0:
        return labels
    sims = embeddings[noise] @ cents.T
    best = sims.argmax(axis=1)
    ok = sims[np.arange(len(noise)), best] >= threshold
    labels[noise[ok]] = np.array(ids)[best[ok]]
    return labels


def ctfidf_keywords(texts, labels, top_n=8):
    """Class-based TF-IDF: treat each cluster as one big document.

    A word scores high for a cluster if it is frequent there and rare across
    other clusters. This gives readable cluster descriptions like
    "battery, hours, charge, lasts".
    """
    df = pd.DataFrame({"text": texts, "label": labels})
    df = df[df.label != -1]
    docs = df.groupby("label")["text"].apply(" ".join)
    vec = CountVectorizer(stop_words="english", token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
    counts = vec.fit_transform(docs.values).toarray().astype(float)
    words = np.array(vec.get_feature_names_out())
    tf = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    avg_words = counts.sum() / len(docs)
    idf = np.log(1 + avg_words / np.maximum(counts.sum(axis=0), 1))
    scores = tf * idf
    out = {}
    for row, label in enumerate(docs.index):
        top = scores[row].argsort()[::-1][:top_n]
        out[int(label)] = [str(words[i]) for i in top if scores[row, i] > 0]
    return out


def aspect_prototypes(embed_fn):
    """Average seed-phrase embedding for each aspect name."""
    names = list(SEED_PHRASES)
    protos = []
    for name in names:
        v = embed_fn(SEED_PHRASES[name]).mean(axis=0)
        protos.append(v / np.linalg.norm(v))
    return names, np.vstack(protos)


def name_clusters(cents, proto_names, protos, min_sim=0.3):
    """Give each cluster the aspect whose prototype is closest to its centroid.

    If nothing is close enough the cluster is called "other". This only names
    clusters; it does not move sentences between them.
    """
    sims = cents @ protos.T
    best = sims.argmax(axis=1)
    names = [proto_names[b] if sims[i, b] >= min_sim else "other" for i, b in enumerate(best)]
    return names, sims.max(axis=1)
