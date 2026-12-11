# Design notes

This file has the details that didn't fit in the README: why each piece is built the way it is, and how the parts connect.

## Data flow and files

```
scripts/download_data.py   Amazon Reviews 2023 (streamed) ──> data/products.csv, data/headphones_reviews.csv.gz
scripts/run_pipeline.py    data/ ──> artifacts/units.parquet   one row per clause, all predictions
                                     artifacts/clusters.json   one entry per cluster: aspect name, size, keywords, examples
                                     artifacts/embeddings.npy  cache (not committed)
                                     artifacts/sentiment.npy   cache
scripts/sample_eval.py     data/ ──> data/eval_sample.csv      200 clauses, no predictions (then labeled into eval_labels.csv)
scripts/run_eval.py        artifacts/ + data/eval_labels.csv ──> results/eval_results.{md,json}, results/eval_predictions.csv
app.py, scripts/demo.py    artifacts/ (+ results/) ──> what you see
```

`units.parquet` is the central table. Its columns:

| Column | Meaning |
|---|---|
| `unit_id`, `review_id`, `sent_idx`, `clause_idx` | where the clause came from |
| `parent_asin`, `short_title`, `type`, `rating` | product info and the review's star rating |
| `text`, `full_sentence` | the clause and the sentence it was cut from |
| `cluster`, `cluster_raw` | HDBSCAN cluster after and before reattaching noise (-1 = noise) |
| `sem_aspect`, `sem_eval_aspect` | semantic aspect name, and the same folded into the 7 eval labels |
| `sem_score`, `sem_label` | transformer sentiment score and label |
| `kw_aspect`, `kw_eval_aspect`, `kw_score`, `kw_label` | the same for the keyword baseline |

`unit_id` depends only on the data file and the clause splitter. If either changes, `evaluate.join_labels` refuses to run, because the labeled texts would no longer match.

## Decisions and why

**Clauses instead of sentences.** The proposal says sentences. Early on I saw that "X is great but Y is bad" is everywhere in headphone reviews. One embedding for that sentence lands between two aspects, and the sentiment model averages it to neutral. Splitting on contrast words is cheap and fixes the most common case. Pieces under 3 words get glued back so "but meh" isn't lost.

**Regex sentence splitting instead of NLTK or spaCy.** It's good enough for review text, and it avoids another model download.

**UMAP + HDBSCAN written out instead of the BERTopic package.** BERTopic is the same recipe (embed, UMAP, HDBSCAN, c-TF-IDF). Writing it out made each step testable on its own, and it let me control the noise handling. I also needed per-clause aspect names, which BERTopic doesn't give you directly. HDBSCAN comes from scikit-learn, so there's no compiled extra package to install.

**`min_cluster_size=40`, `min_samples=10`.** I picked these once for about 42k clauses (roughly 0.1% of the data per cluster minimum) and didn't sweep them. The 212 clusters they gave looked reasonable when I read the top ones. A sweep is an obvious next step.

**Noise reattachment at cosine 0.5.** Raw HDBSCAN noise was 35% of clauses. That much text would go missing from every aspect. At 0.5 a clause has to be really close to a cluster centroid to join it, and that brings noise to 7%.

**Naming clusters with seed phrases.** The clusters come from the data, but a shopper needs names like "comfort". I wrote 3 to 7 example sentences per aspect and compare their mean embedding to each cluster centroid. The same aspect list drives the keyword baseline's keyword lists, so both methods aim at the same targets. The weakness is that a generic cluster ("I love these earbuds") is still closest to some product aspect. More "general" seed phrases helped, but didn't fully fix it.

**Non-product aspects are set aside, not deleted.** Shipping, generic praise, and unclustered text still show up in their own expander in the app. They're excluded from the ranking because "arrived damaged" says nothing about how the headphones sound or fit.

**Sentiment thresholds.** Transformer: ±0.3 on P(pos) − P(neg). Lexicon: ±0.05, VADER's usual cut-off. I chose both before running the evaluation and didn't tune them on it.

**Polarization formula.** `1 - |pos - neg| / (pos + neg)` is simple and easy to explain. `aspect_table` also computes the standard deviation of scores, but std mixes in neutral clauses, which makes it harder to read, so it isn't used for ranking. Ranking uses balance, then volume as a tie-breaker. The minimum support (30 overall, 10 per product) keeps tiny 2-vs-2 aspects from ranking first.

## Labeling rules for `data/eval_labels.csv`

1. Read the clause. Use `full_sentence` only to work out what a pronoun refers to.
2. Aspect is one of sound, comfort, battery, build, price, shipping, other.
   - sound: audio quality, bass, volume, clarity, distortion.
   - comfort: fit, staying in, pressure, pain, weight on the head, size for a child.
   - battery: battery life, charging.
   - build: durability, breaking, cords, materials, washing survival, one side dying.
   - price: value, cost, cheap vs expensive.
   - shipping: delivery, packaging, seller, customer service, missing items in the box.
   - other: noise cancelling, mic and calls, connectivity, controls, apps, generic praise or complaint, stories, non-English.
3. If two product aspects appear, take the first one mentioned.
4. Sentiment is positive, negative, or mixed. Mixed covers neutral statements and two-sided ones ("good enough").

The 200 labels were done by hand following these rules, blind to model output.

## Tests

`tests/` runs without network or model downloads:

- `test_preprocess.py`: HTML cleaning, sentence and clause splitting, short-piece gluing.
- `test_polarization.py`: balance math, polarized rule, ranking order, shipping set aside.
- `test_baseline.py`: keyword aspect assignment, the paraphrase weakness, lexicon sentiment with negation.
- `test_cluster.py`: c-TF-IDF, noise reattachment threshold, prototype naming.
- `test_evaluate.py`: metrics on a toy frame, and the mismatched-text check.
- `test_pipeline_smoke.py`: the real UMAP + HDBSCAN + naming path on synthetic embeddings with a fake embedder.
