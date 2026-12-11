# Semantic Aspect Discovery for Headphone Reviews

CS 410 (Text Information Systems), Fall 2026. Sri Kondapalli (individual project).

Star ratings average over everything people say about a product. For headphones that hides the interesting part: a product can have great sound and a fit that half the buyers find painful, and a 4.5 average looks the same either way. The goal here is to find the aspects where reviewers disagree, not just what they say most often.

The pipeline splits reviews into clauses, embeds them with a sentence-embedding model, and clusters the embeddings to get aspects (sound, comfort, battery, ...) from the data instead of a fixed keyword list. Each clause gets a sentiment score, and aspects are ranked by how polarized the opinions are. I compare it against a keyword baseline (TF-IDF aspect matching plus a sentiment lexicon) on 200 hand-labeled clauses. A small Streamlit app shows the results per product.

## Video

10-minute narrated walkthrough with a live demo of the app: https://youtu.be/YuDQ0mcR22s

The same video is also in the repo as [`presentation/demo_video.mp4`](presentation/demo_video.mp4), and the script is in [`presentation/script.md`](presentation/script.md).

## Quick start

The pipeline output is checked in under `artifacts/`, so the app runs without torch or any models:

```bash
pip install -r requirements-app.txt
streamlit run app.py                  # http://localhost:8501
```

Full install (tests, pipeline, evaluation):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pytest -q                   # 18 tests
python scripts/run_pipeline.py        # ~10 min on CPU the first time
python scripts/run_eval.py            # writes results/eval_results.md
python scripts/demo.py --product B0BNC1QBH6   # CLI ranking for one product
```

The first pipeline run downloads all-MiniLM-L6-v2 (~90 MB) and twitter-roberta-base-sentiment-latest (~500 MB) from Hugging Face. Installing the CPU build of torch first avoids pulling the CUDA build. I tested both installs in fresh virtual environments on Python 3.13 (Linux); 3.10+ should be fine. For a quick check, `run_pipeline.py --limit 300` runs on 300 reviews in about a minute, but it overwrites `artifacts/` (`git checkout artifacts` restores it).

## Data

Amazon Reviews 2023 (Hou et al., 2024), Electronics category. The full file is 6.5 GB, so `scripts/download_data.py` streams it and keeps a small slice:

- products under the "Headphones & Earbuds" category node (this excludes cases, ear pads, adapters)
- the most-rated products per type, with a quota of 10 earbuds, 9 over-ear and 5 on-ear (otherwise it's almost all cheap earbuds)
- up to 500 reviews per product, reservoir-sampled so no time period is favored

That gives 24 products and 11,011 reviews (2011 to 2023), stored in `data/` (1.2 MB). The dataset is for research use; the sample is included so the project runs without the full download. Ratings are skewed positive (63% 5-star, 10% 1-star). After cleaning there are 10,424 reviews, 37,330 sentences and 41,795 clauses.

A few things about the data affected the design. Many sentences contain two opinions ("the sound is amazing but they hurt my ears"); 4,279 sentences split into more than one clause. A lot of text isn't about the product (shipping, gifts, "great product!"). There are some Spanish reviews, which end up in their own cluster. Two OnePlus products have huge rating counts but very few written reviews, so there isn't much to show for them.

## Method

```
reviews ──> clean ──> sentences ──> clauses ──┬──> MiniLM embeddings ──> UMAP ──> HDBSCAN ──> clusters ──> aspect names
                                              ├──> RoBERTa sentiment score per clause
                                              └──> (baseline) TF-IDF keyword aspect + lexicon sentiment
                                                               │
                                 aspect x sentiment counts ──> polarization score ──> ranking ──> Streamlit app
```

| File (`src/aspects/`) | Purpose |
|---|---|
| `data.py` | load CSV, strip HTML (`<br>` becomes a sentence break), drop empty/duplicate reviews |
| `preprocess.py` | sentence splitting, then clause splitting on contrast words (but, however, although, though, yet, except, `;`) |
| `embed.py` | `all-MiniLM-L6-v2`, normalized embeddings |
| `cluster.py` | UMAP, HDBSCAN, noise reassignment, c-TF-IDF keywords, cluster naming |
| `sentiment.py` | `twitter-roberta-base-sentiment-latest`, score = P(pos) - P(neg) |
| `aspect_defs.py` | aspect seed phrases (for naming) and keyword lists (for the baseline) |
| `baseline.py` | TF-IDF keyword aspects and lexicon sentiment |
| `polarization.py` | polarization score and ranking |
| `pipeline.py` | end-to-end run, caches to `artifacts/` |
| `evaluate.py` | evaluation metrics |

### Aspects from clustering

This follows the BERTopic recipe, written out step by step so each part can be tested on its own:

1. Embed each clause separately, so two opinions in one sentence can go to different aspects.
2. Reduce to 5 dimensions with UMAP (HDBSCAN doesn't work well in 384 dimensions), then cluster with HDBSCAN (`min_cluster_size=40`). This gave 212 clusters without choosing a number up front.
3. HDBSCAN left 35% of clauses as noise. A noise clause joins its nearest cluster centroid if the cosine similarity is at least 0.5, which brings noise down to 7%. The rest is "other".
4. Each cluster is named after the aspect whose seed phrases (a handful of example sentences per aspect) are closest to its centroid, or "other" if nothing is above 0.3. Naming doesn't move clauses between clusters. The app shows the c-TF-IDF keywords next to each name so it can be checked.
5. Shipping and generic praise get their own seed phrases, so those clusters are shown separately and not ranked as product aspects.

The clustering also produced some finer aspects (connectivity, noise cancelling, mic, controls). They show up in the app and count as "other" in the evaluation.

### Sentiment and polarization

Clause sentiment is P(positive) - P(negative) from a RoBERTa model trained on tweets, which are short and informal like review clauses. Above 0.3 is positive, below -0.3 negative, and the middle is "mixed".

For an aspect with `pos` positive and `neg` negative clauses:

```
polarization = 1 - |pos - neg| / (pos + neg)
```

This is 1 for an even split and 0 when everyone agrees. Aspects need at least 30 opinionated clauses to be ranked (10 when looking at one product). An aspect is flagged as polarized when the smaller side is at least 30% of opinions. I started with 20%, but at corpus scale nearly every aspect passed that, so I raised it after looking at the corpus distribution (not the labeled set).

### Keyword baseline

Same aspect list, no embeddings. Aspect: TF-IDF cosine similarity between the clause and each aspect's keyword list, "other" if there's no overlap. Sentiment: sum of VADER lexicon valences, flipping a word's sign if a negation appears in the 3 words before it, normalized to [-1, 1]; thresholds at ±0.05. I left out VADER's other heuristics to keep it a plain lexicon method.

## Evaluation

### Labeled set

`scripts/sample_eval.py` samples 200 clauses stratified by product (8 or 9 each) and exports them without model predictions. I labeled each one by hand with an aspect (sound, comfort, battery, build, price, shipping, other) and a sentiment (positive, negative, mixed), in `data/eval_labels.csv`. Labeling rules:

- label the clause itself; the full sentence is only for resolving "it"/"they"
- if a clause has several aspects, use the first product aspect
- noise cancelling, mic, connectivity, controls and generic praise count as "other"
- "mixed" covers neutral and two-sided clauses
- defects ("one side stopped working") are build; "muffled sound" is sound

Label counts: 99 other, 30 sound, 26 comfort, 20 build, 12 price, 8 battery, 5 shipping; 102 positive, 54 negative, 44 mixed. Battery and shipping are too small to say much about.

### Results

Full output is in `results/eval_results.md`, with per-clause predictions in `results/eval_predictions.csv`.

| Metric (200 clauses) | Semantic | Keyword |
|---|---|---|
| Aspect accuracy | 0.63 | 0.72 |
| Aspect macro-F1 | 0.57 | 0.64 |
| Sentiment accuracy | 0.81 | 0.62 |
| Sentiment macro-F1 | 0.78 | 0.57 |

**The keyword baseline is better at assigning single clauses to aspects.** I didn't expect that. It has higher F1 on comfort (0.61 vs 0.47), build (0.50 vs 0.40) and price (0.63 vs 0.45); the semantic side only wins on battery (0.82 vs 0.73). Looking through the 74 semantic errors, most come from cluster naming rather than the embeddings. 32 are generic "other" clauses that ended up in clusters with product-aspect names; for example, a cluster of "I love these earbuds" clauses was named comfort. Another common case is a clause about two aspects at once, which can only go in one cluster.

**For finding disagreement, the semantic pipeline does better.** Counting an opinion as recovered when both aspect and sentiment are correct:

| Aspect | Semantic pos | Semantic neg | Keyword pos | Keyword neg |
|---|---|---|---|---|
| sound | 17/20 | 4/8 | 9/20 | 1/8 |
| comfort | 3/11 | 5/11 | 4/11 | 1/11 |
| battery | 4/4 | 1/2 | 2/4 | 2/2 |
| build | 4/9 | 2/11 | 4/9 | 3/11 |
| price | 7/11 | 0/1 | 5/11 | 0/1 |

The difference is mostly on the negative side (e.g., 5 vs 1 of 11 negative comfort clauses). Applying the polarization rule to the labeled set, the gold labels say comfort, build and battery are split, and sound and price aren't. The semantic pipeline agrees on all five; the keyword baseline calls comfort and build one-sided.

To see which component matters, I swapped them:

| Aspects | Sentiment | Opinions recovered (of 88) | Polarized flags correct |
|---|---|---|---|
| semantic | transformer | 47 | 5/5 |
| keyword | transformer | 44 | 4/5 |
| semantic | lexicon | 34 | 3/5 |
| keyword | lexicon | 31 | 3/5 |

Most of the improvement comes from the transformer sentiment model, not the clustering. The lexicon misses complaints without negative words ("they slip off when I lie down"). Semantic aspects add a smaller gain on top (44 to 47) and are the only setup that gets all five polarized flags right.

### On the full corpus

Across all 41,795 clauses, sound is mostly positive (5,503 vs 1,701), comfort is split (3,515 vs 2,176) and build is about even (860 vs 855). Shipping (1,111) and generic praise (5,327) are set aside.

The Sony WH-CH510 (4.5 stars, 36,452 ratings) is a clear example. Sound is 256 positive vs 57 negative, while comfort is 86 vs 88 (polarization 0.99, ranked first). The JBL Tune 510BT (sound 236/44, comfort 91/116) and Sony WH-1000XM4 (comfort 108/111) look similar. The keyword baseline has WH-CH510 comfort at 113 vs 56, i.e. mostly positive. I can't verify the true split for a whole product, but the labeled-set results suggest the semantic numbers are closer.

## Limitations

- 200 labels from one annotator, so no agreement numbers, and only 5 shipping and 8 battery examples.
- Cluster names depend on hand-written seed phrases. I adjusted them by looking at clusters (not the labeled set), but it's still manual tuning, and it's the main source of aspect errors.
- Clause splitting only uses contrast words, so "comfortable, great sound and amazing battery" stays one clause with one aspect.
- The sentiment model was trained on tweets. It misses sarcasm and is inconsistent on comparisons ("not as good as my old pair").
- Thresholds (30% polarized cut-off, 0.3 and 0.5 similarity) are judgment calls, results use one random seed, and there are only 24 products.

## Repo layout

```
app.py                  Streamlit app
src/aspects/            pipeline code (see table above)
scripts/                download_data, run_pipeline, sample_eval, run_eval, demo
tests/                  pytest tests (no model downloads needed)
data/                   products.csv, headphones_reviews.csv.gz, eval_labels.csv
artifacts/              pipeline output used by the app
results/                evaluation output
docs/DESIGN.md          more detail on design decisions
presentation/           narrated video and its script
```

## References

- Hou, Li, He, Yan, Chen, McAuley. *Bridging Language and Items for Retrieval and Recommendation* (Amazon Reviews 2023), 2024.
- Grootendorst. *BERTopic: Neural topic modeling with a class-based TF-IDF procedure*, 2022.
- McInnes, Healy, Melville. *UMAP*, 2018. Campello, Moulavi, Sander. *HDBSCAN*, 2013.
- Reimers, Gurevych. *Sentence-BERT*, 2019.
- Loureiro et al. *TimeLMs* (twitter-roberta-base-sentiment-latest), 2022.
- Hutto, Gilbert. *VADER*, 2014.
