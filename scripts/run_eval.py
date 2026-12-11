"""Evaluate both methods against data/eval_labels.csv.

Needs artifacts/units.parquet from scripts/run_pipeline.py.
Writes results/eval_results.json and results/eval_results.md.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from aspects import evaluate  # noqa: E402


def md_table(rows, header):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def main():
    labels = pd.read_csv(ROOT / "data" / "eval_labels.csv")
    units = pd.read_parquet(ROOT / "artifacts" / "units.parquet")
    res, m = evaluate.evaluate(labels, units)
    sem_rank, kw_rank = evaluate.corpus_rankings(units)
    res["corpus_semantic"] = sem_rank.to_dict("records")
    res["corpus_keyword"] = kw_rank.to_dict("records")
    res["corpus_coverage"] = {
        "semantic_other_share": round(float((units.sem_eval_aspect == "other").mean()), 3),
        "keyword_other_share": round(float((units.kw_eval_aspect == "other").mean()), 3),
        "n_clauses": len(units),
    }

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "eval_results.json").write_text(json.dumps(res, indent=1, default=str))
    m.to_csv(out / "eval_predictions.csv", index=False,
             columns=["unit_id", "text", "aspect", "sentiment", "sem_aspect", "sem_eval_aspect",
                      "kw_aspect", "kw_eval_aspect", "sem_label", "sem_score", "kw_label", "kw_score"])

    S, K = res["semantic"], res["keyword"]
    md = ["# Evaluation results", "",
          f"{res['n_labeled']} hand-labeled clauses from data/eval_labels.csv.", "",
          "## Overall", "",
          md_table([["Aspect accuracy", S["aspect"]["accuracy"], K["aspect"]["accuracy"]],
                    ["Aspect macro-F1", S["aspect"]["macro_f1"], K["aspect"]["macro_f1"]],
                    ["Sentiment accuracy", S["sentiment"]["accuracy"], K["sentiment"]["accuracy"]],
                    ["Sentiment macro-F1", S["sentiment"]["macro_f1"], K["sentiment"]["macro_f1"]]],
                   ["Metric", "Semantic", "Keyword"]), "",
          "## Aspect F1 per label", "",
          md_table([[a, S["aspect"]["per_label"][a]["support"], S["aspect"]["per_label"][a]["f1"],
                     K["aspect"]["per_label"][a]["f1"]] for a in S["aspect"]["per_label"]],
                   ["Aspect", "Gold count", "Semantic F1", "Keyword F1"]), "",
          "## Opinion recovery (right aspect AND right sentiment)", "",
          md_table([[a, S["opinion_recovery"][a]["positive"], S["opinion_recovery"][a]["negative"],
                     K["opinion_recovery"][a]["positive"], K["opinion_recovery"][a]["negative"]]
                    for a in S["opinion_recovery"]],
                   ["Aspect", "Semantic pos", "Semantic neg", "Keyword pos", "Keyword neg"]), "",
          "## Polarized on the labeled set (pos/neg counts)", "",
          md_table([[a, f"{g['pos']}/{g['neg']} {'Y' if g['polarized'] else 'N'}",
                     f"{S['polarization_flags'][a]['pos']}/{S['polarization_flags'][a]['neg']} {'Y' if S['polarization_flags'][a]['polarized'] else 'N'}",
                     f"{K['polarization_flags'][a]['pos']}/{K['polarization_flags'][a]['neg']} {'Y' if K['polarization_flags'][a]['polarized'] else 'N'}"]
                    for a, g in res["gold_polarization_flags"].items()],
                   ["Aspect", "Gold", "Semantic", "Keyword"]), "",
          "## Ablation: which part catches the disagreements?", "",
          md_table([[r["aspects"], r["sentiment"], r["opinions_recovered"], r["polarized_flags_matching_gold"]]
                    for r in res["ablation"]],
                   ["Aspects from", "Sentiment from", "Opinions recovered", "Polarized flags matching gold"]), "",
          "## Where the methods disagree", ""]
    d = res["disagreements"]
    md += [f"Opinionated product-aspect clauses: {d['n_opinionated']}. Both right: {d['both_right']}, "
           f"semantic only: {d['semantic_right_keyword_wrong']}, keyword only: {d['keyword_right_semantic_wrong']}, "
           f"both wrong: {d['both_wrong']}.", "", "Semantic right, keyword wrong:", ""]
    md += [f"- \"{e['text']}\" (gold {e['aspect']}, keyword said {e['kw_eval_aspect']})" for e in d["sem_only_examples"]]
    md += ["", "Keyword right, semantic wrong:", ""]
    md += [f"- \"{e['text']}\" (gold {e['aspect']}, semantic said {e['sem_eval_aspect']})" for e in d["kw_only_examples"]]
    cols = ["aspect", "n_clauses", "n_pos", "n_neg", "balance", "polarized"]
    md += ["", "## Corpus-level polarization ranking (all clauses)", "", "Semantic:", "",
           md_table(sem_rank[cols].round(3).values.tolist(), cols), "", "Keyword:", "",
           md_table(kw_rank[cols].round(3).values.tolist(), cols), "",
           f"Share of clauses put in 'other': semantic {res['corpus_coverage']['semantic_other_share']}, "
           f"keyword {res['corpus_coverage']['keyword_other_share']} (of {res['corpus_coverage']['n_clauses']})."]
    (out / "eval_results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
