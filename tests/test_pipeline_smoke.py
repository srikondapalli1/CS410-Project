"""Clustering + naming end to end on fake embeddings (no model download)."""
import numpy as np
import pandas as pd

from aspects import pipeline
from aspects.aspect_defs import SEED_PHRASES

DIM = 32
rng = np.random.default_rng(0)
CENTERS = {name: rng.normal(size=DIM) for name in ("sound", "comfort", "battery")}


def fake_embed(texts):
    """Seed phrases for sound/comfort/battery land on their centers; others are random."""
    out = []
    for t in texts:
        name = next((n for n, ph in SEED_PHRASES.items() if t in ph), None)
        v = CENTERS[name] if name in CENTERS else rng.normal(size=DIM) * 0.01 + rng.normal(size=DIM)
        out.append(v / np.linalg.norm(v))
    return np.vstack(out)


def test_assign_semantic_recovers_groups():
    rows, embs = [], []
    for name, c in CENTERS.items():
        for i in range(80):
            v = c + rng.normal(scale=0.05, size=DIM)
            embs.append(v / np.linalg.norm(v))
            rows.append({"text": f"{name} clause {i}", "truth": name})
    units = pd.DataFrame(rows)
    emb = np.vstack(embs).astype(np.float32)
    out, info = pipeline.assign_semantic(units, emb, fake_embed, min_cluster_size=20, min_samples=5)
    acc = (out["sem_aspect"] == out["truth"]).mean()
    assert acc > 0.9
    assert {c["aspect"] for c in info} >= {"sound", "comfort", "battery"}
