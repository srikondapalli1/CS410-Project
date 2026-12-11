import numpy as np

from aspects.cluster import centroids, ctfidf_keywords, name_clusters, reassign_noise


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def test_ctfidf_finds_distinctive_words():
    texts = ["battery lasts hours", "battery charge hours", "bass sound great", "sound bass treble"]
    kw = ctfidf_keywords(texts, np.array([0, 0, 1, 1]), top_n=2)
    assert set(kw[0]) <= {"battery", "hours", "charge", "lasts"}
    assert "bass" in kw[1] or "sound" in kw[1]


def test_reassign_noise_only_when_close():
    emb = np.vstack([unit([1, 0, 0]), unit([1, 0.1, 0]), unit([0, 1, 0]), unit([0, 1, 0.1]),
                     unit([0.95, 0.05, 0]), unit([0, 0, 1])])
    labels = np.array([0, 0, 1, 1, -1, -1])
    out = reassign_noise(emb, labels, threshold=0.5)
    assert out[4] == 0      # close to cluster 0
    assert out[5] == -1     # far from everything, stays noise


def test_name_clusters_uses_nearest_prototype_or_other():
    emb = np.vstack([unit([1, 0, 0]), unit([0, 1, 0]), unit([0, 0, 1])])
    ids, cents = centroids(emb, np.array([0, 1, 2]))
    protos = np.vstack([unit([1, 0.1, 0]), unit([0, 1, 0.1])])
    names, _ = name_clusters(cents, ["sound", "comfort"], protos, min_sim=0.5)
    assert names == ["sound", "comfort", "other"]
