# Evaluation results

200 hand-labeled clauses from data/eval_labels.csv.

## Overall

| Metric | Semantic | Keyword |
|---|---|---|
| Aspect accuracy | 0.63 | 0.72 |
| Aspect macro-F1 | 0.569 | 0.638 |
| Sentiment accuracy | 0.81 | 0.615 |
| Sentiment macro-F1 | 0.776 | 0.571 |

## Aspect F1 per label

| Aspect | Gold count | Semantic F1 | Keyword F1 |
|---|---|---|---|
| sound | 30 | 0.667 | 0.679 |
| comfort | 26 | 0.467 | 0.612 |
| battery | 8 | 0.824 | 0.727 |
| build | 20 | 0.4 | 0.5 |
| price | 12 | 0.452 | 0.632 |
| shipping | 5 | 0.444 | 0.5 |
| other | 99 | 0.729 | 0.816 |

## Opinion recovery (right aspect AND right sentiment)

| Aspect | Semantic pos | Semantic neg | Keyword pos | Keyword neg |
|---|---|---|---|---|
| sound | 17/20 | 4/8 | 9/20 | 1/8 |
| comfort | 3/11 | 5/11 | 4/11 | 1/11 |
| battery | 4/4 | 1/2 | 2/4 | 2/2 |
| build | 4/9 | 2/11 | 4/9 | 3/11 |
| price | 7/11 | 0/1 | 5/11 | 0/1 |

## Polarized on the labeled set (pos/neg counts)

| Aspect | Gold | Semantic | Keyword |
|---|---|---|---|
| sound | 20/8 N | 30/6 N | 18/3 N |
| comfort | 11/11 Y | 13/8 Y | 12/3 N |
| battery | 4/2 Y | 4/3 Y | 6/6 Y |
| build | 9/11 Y | 5/3 Y | 12/5 N |
| price | 11/1 N | 14/4 N | 5/1 N |

## Ablation: which part catches the disagreements?

| Aspects from | Sentiment from | Opinions recovered | Polarized flags matching gold |
|---|---|---|---|
| semantic | transformer | 47/88 | 5/5 |
| semantic | lexicon | 34/88 | 3/5 |
| keyword | transformer | 44/88 | 4/5 |
| keyword | lexicon | 31/88 | 3/5 |

## Where the methods disagree

Opinionated product-aspect clauses: 88. Both right: 38, semantic only: 15, keyword only: 12, both wrong: 23.

Semantic right, keyword wrong:

- "if I am laying down, sometimes they slip off" (gold comfort, keyword said other)
- "All I have to say is really good bang for your buck" (gold price, keyword said other)
- "Really cheap product - my daughter was so sad that they broke so quickly" (gold build, keyword said price)
- "The sound quality is not as good as my Dizio wireless headphones" (gold sound, keyword said build)
- "Great sound quality" (gold sound, keyword said build)
- "Amazing sound quality!!" (gold sound, keyword said build)

Keyword right, semantic wrong:

- "Cheap, flimsy crap" (gold build, semantic said price)
- "Whether it’s one ear or both, I still can’t hear clearly even with the volume turned all the way up" (gold sound, semantic said comfort)
- "The first is when the earphones themselves begin to vibrate against your skin, and the second is when the music or sound starts to distort" (gold sound, semantic said comfort)
- "Sticky cord and just okay sound" (gold build, semantic said sound)
- "this is the second pair that has broken on the right side in the same spot" (gold build, semantic said other)
- "Furthermore, the Backbeat pro is the coolest on my ears of any of the headphones I'm comparing" (gold comfort, semantic said sound)

## Corpus-level polarization ranking (all clauses)

Semantic:

| aspect | n_clauses | n_pos | n_neg | balance | polarized |
|---|---|---|---|---|---|
| build | 2499 | 860 | 855 | 0.997 | True |
| mic | 1500 | 503 | 522 | 0.981 | True |
| comfort | 7605 | 3515 | 2176 | 0.765 | True |
| connectivity | 2222 | 996 | 602 | 0.753 | True |
| battery | 1991 | 954 | 510 | 0.697 | True |
| noise_cancelling | 2116 | 1034 | 536 | 0.683 | True |
| controls | 1891 | 315 | 902 | 0.518 | False |
| sound | 8794 | 5503 | 1701 | 0.472 | False |
| price | 3368 | 2170 | 633 | 0.452 | False |
| other | 3371 | 1008 | 979 | 0.985 | True |
| shipping | 1111 | 465 | 329 | 0.829 | True |
| general | 5327 | 3767 | 722 | 0.322 | False |

Keyword:

| aspect | n_clauses | n_pos | n_neg | balance | polarized |
|---|---|---|---|---|---|
| controls | 872 | 380 | 226 | 0.746 | True |
| mic | 971 | 454 | 214 | 0.641 | True |
| build | 2894 | 1600 | 718 | 0.619 | True |
| connectivity | 2479 | 1118 | 487 | 0.607 | True |
| battery | 2656 | 1305 | 519 | 0.569 | False |
| noise_cancelling | 2171 | 1298 | 499 | 0.555 | False |
| comfort | 4839 | 2815 | 964 | 0.51 | False |
| sound | 3984 | 2417 | 662 | 0.43 | False |
| price | 2861 | 1988 | 357 | 0.304 | False |
| shipping | 1097 | 518 | 177 | 0.509 | False |
| other | 16971 | 8070 | 2513 | 0.475 | False |

Share of clauses put in 'other': semantic 0.393, keyword 0.561 (of 41795).
