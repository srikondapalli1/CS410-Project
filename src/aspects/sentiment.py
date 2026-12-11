"""Clause sentiment with twitter-roberta-base-sentiment-latest, score = P(pos) - P(neg)."""
import numpy as np

MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"
POS_T = 0.3   # above this the clause counts as clearly positive
NEG_T = -0.3  # below this it counts as clearly negative

_pipe = None


def score_to_label(score, pos_t=POS_T, neg_t=NEG_T):
    """Map a score to positive / negative / mixed.

    "mixed" covers both neutral clauses and ones where the model is torn,
    matching the three labels used in the hand-labeled set.
    """
    if score > pos_t:
        return "positive"
    if score < neg_t:
        return "negative"
    return "mixed"


def _load():
    global _pipe
    if _pipe is None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        torch.set_num_threads(max(1, torch.get_num_threads()))
        tok = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).eval()
        _pipe = (tok, model)
    return _pipe


def score(texts, batch_size=64, progress=False):
    """Return an array of sentiment scores in [-1, 1] for each text."""
    import torch
    tok, model = _load()
    labels = {v.lower(): k for k, v in model.config.id2label.items()}
    pos_i, neg_i = labels["positive"], labels["negative"]
    texts = list(texts)
    # Sorting by length means each batch pads to a similar size, which is a
    # big speedup on CPU.
    order = np.argsort([len(t) for t in texts])
    out = np.zeros(len(texts), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            idx = order[start:start + batch_size]
            enc = tok([texts[i] for i in idx], padding=True, truncation=True,
                      max_length=96, return_tensors="pt")
            probs = torch.softmax(model(**enc).logits, dim=-1).numpy()
            out[idx] = probs[:, pos_i] - probs[:, neg_i]
            if progress and (start // batch_size) % 50 == 0:
                print(f"  sentiment {start}/{len(texts)}", flush=True)
    return out
