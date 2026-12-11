"""Evaluation of both methods on the labeled clauses.

Aspect and sentiment accuracy/F1, opinion recovery, polarization flags,
disagreement examples, and the aspect/sentiment ablation.
"""
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from . import EVAL_ASPECTS, SENTIMENTS
from .polarization import aspect_table, is_polarized

METHODS = {"semantic": ("sem_eval_aspect", "sem_label"), "keyword": ("kw_eval_aspect", "kw_label")}
PRODUCT_ASPECTS = [a for a in EVAL_ASPECTS if a not in ("shipping", "other")]


def join_labels(labels, units):
    """Attach predictions to the labeled clauses by unit_id, checking the text matches."""
    m = labels.merge(units, on="unit_id", suffixes=("", "_pred"))
    bad = (m["text"] != m["text_pred"]).sum()
    if bad:
        raise ValueError(f"{bad} labeled clauses do not match the pipeline output; "
                         "was the data or the clause splitter changed?")
    return m


def classification_scores(gold, pred, labels):
    p, r, f, s = precision_recall_fscore_support(gold, pred, labels=labels, average=None, zero_division=0)
    return {
        "accuracy": round(accuracy_score(gold, pred), 3),
        "macro_f1": round(f1_score(gold, pred, labels=labels, average="macro", zero_division=0), 3),
        "per_label": {lab: {"precision": round(p[i], 3), "recall": round(r[i], 3),
                            "f1": round(f[i], 3), "support": int(s[i])} for i, lab in enumerate(labels)},
    }


def opinion_recovery(m, aspect_col, label_col):
    """Per aspect: of the gold positive / negative clauses, how many did the method get fully right?"""
    out = {}
    for a in PRODUCT_ASPECTS:
        row = {}
        for side in ("positive", "negative"):
            g = m[(m.aspect == a) & (m.sentiment == side)]
            hit = ((g[aspect_col] == a) & (g[label_col] == side)).sum()
            row[side] = f"{int(hit)}/{len(g)}"
        out[a] = row
    return out


def polarization_flags(m, aspect_col, label_col):
    flags = {}
    for a in PRODUCT_ASPECTS:
        g = m[m[aspect_col] == a]
        pos, neg = int((g[label_col] == "positive").sum()), int((g[label_col] == "negative").sum())
        flags[a] = {"pos": pos, "neg": neg, "polarized": is_polarized(pos, neg, min_support=3)}
    return flags


def disagreement_examples(m, n=6):
    """Opinionated product-aspect clauses where exactly one method gets the aspect right."""
    opin = m[m.aspect.isin(PRODUCT_ASPECTS) & m.sentiment.isin(["positive", "negative"])]
    sem_only = opin[(opin.sem_eval_aspect == opin.aspect) & (opin.kw_eval_aspect != opin.aspect)]
    kw_only = opin[(opin.kw_eval_aspect == opin.aspect) & (opin.sem_eval_aspect != opin.aspect)]
    cols = ["text", "aspect", "sentiment", "sem_eval_aspect", "kw_eval_aspect"]
    return {
        "n_opinionated": len(opin),
        "semantic_right_keyword_wrong": len(sem_only),
        "keyword_right_semantic_wrong": len(kw_only),
        "both_right": int(((opin.sem_eval_aspect == opin.aspect) & (opin.kw_eval_aspect == opin.aspect)).sum()),
        "both_wrong": int(((opin.sem_eval_aspect != opin.aspect) & (opin.kw_eval_aspect != opin.aspect)).sum()),
        "sem_only_examples": sem_only[cols].head(n).to_dict("records"),
        "kw_only_examples": kw_only[cols].head(n).to_dict("records"),
    }


def corpus_rankings(units, min_support=30):
    """Polarization ranking over all clauses for both methods (no gold labels needed)."""
    sem = aspect_table(units, "sem_aspect", "sem_label", "sem_score", min_support)
    kw = aspect_table(units, "kw_aspect", "kw_label", "kw_score", min_support)
    return sem, kw


def ablation(m):
    """Swap the aspect and sentiment parts between methods.

    The semantic pipeline changes two things at once (embeddings for aspects,
    a transformer for sentiment). Mixing them shows which part is responsible
    for catching the disagreements.
    """
    gold = polarization_flags(m, "aspect", "sentiment")
    rows = []
    for a_name, a_col in (("semantic", "sem_eval_aspect"), ("keyword", "kw_eval_aspect")):
        for s_name, s_col in (("transformer", "sem_label"), ("lexicon", "kw_label")):
            rec = opinion_recovery(m, a_col, s_col)
            hits = sum(int(v.split("/")[0]) for r in rec.values() for v in r.values())
            total = sum(int(v.split("/")[1]) for r in rec.values() for v in r.values())
            flags = polarization_flags(m, a_col, s_col)
            agree = sum(flags[a]["polarized"] == gold[a]["polarized"] for a in PRODUCT_ASPECTS)
            rows.append({"aspects": a_name, "sentiment": s_name, "opinions_recovered": f"{hits}/{total}",
                         "polarized_flags_matching_gold": f"{agree}/{len(PRODUCT_ASPECTS)}"})
    return rows


def evaluate(labels, units):
    m = join_labels(labels, units)
    res = {"n_labeled": len(m)}
    for name, (acol, lcol) in METHODS.items():
        res[name] = {
            "aspect": classification_scores(m.aspect, m[acol], EVAL_ASPECTS),
            "sentiment": classification_scores(m.sentiment, m[lcol], SENTIMENTS),
            "opinion_recovery": opinion_recovery(m, acol, lcol),
            "polarization_flags": polarization_flags(m, acol, lcol),
        }
    res["gold_polarization_flags"] = polarization_flags(m, "aspect", "sentiment")
    res["disagreements"] = disagreement_examples(m)
    res["ablation"] = ablation(m)
    return res, m
