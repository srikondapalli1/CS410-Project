"""Sentence embeddings (all-MiniLM-L6-v2)."""
import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_model = None


def get_model(name=MODEL_NAME):
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer  # slow import, keep lazy
        _model = SentenceTransformer(name, device="cpu")
    return _model


def embed(texts, batch_size=128, show_progress=False):
    """Return L2-normalized embeddings, so a dot product is cosine similarity."""
    model = get_model()
    vecs = model.encode(list(texts), batch_size=batch_size, show_progress_bar=show_progress,
                        normalize_embeddings=True, convert_to_numpy=True)
    return vecs.astype(np.float32)
