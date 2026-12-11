# Presentation script (about 10 minutes)

The timestamps match `presentation/demo_video.mp4`, the narrated 10-minute video. Slides cover 0:00 to 4:00 and 6:30 to 10:00. The demo part (4:00 to 6:30) is a screen recording of the live app (`streamlit run app.py`), with each click timed to the lines below. Every number below comes from `results/eval_results.md` or the app.

---

**[0:00 to 0:45] Slide 1: Title**

Hi, I'm Sri, and this is my CS 410 final project: semantic aspect discovery for product reviews. I worked on this alone. The short version is that I built a tool that reads headphone reviews and tells you which parts of the product people disagree about, instead of just giving you an average. I'll go through the problem, how the system works, a demo on real Amazon reviews, how it did against a keyword baseline, and what doesn't work well yet.

**[0:45 to 1:45] Slide 2: Why the average isn't enough**

So here's the problem. Take the Sony WH-CH510. It has 4.5 stars from about 36,000 ratings. That sounds great. But a 4.5 can mean everyone is pretty happy with everything, or it can mean everyone loves the sound and half the people can't stand wearing them. Those are very different products if you're the person with a big head or sensitive ears.

An average hides that, because a 50/50 split averages out to "okay". Amazon's review highlights tell you what people mention a lot, but they don't really tell you where people split. So the idea is to rank aspects by how polarized the opinions are, not by the mean.

**[1:45 to 2:30] Slide 3: Data**

For data I used the Amazon Reviews 2023 dataset from McAuley's lab at UCSD. The Electronics category alone is 6.5 gigabytes, so I wrote a script that streams it and only keeps headphones. I took 24 popular products: 10 earbuds, 9 over-ear, and 5 on-ear, and up to 500 reviews each. That came out to about 11,000 reviews. After cleaning and splitting, that's about 42,000 clauses. The data is messy in useful ways. People mix two opinions in one sentence, they talk about shipping and gifts a lot, and some reviews are in Spanish.

**[2:30 to 3:20] Slide 4: Architecture**

Here's the pipeline. Reviews get cleaned and split into sentences, and then into clauses on words like "but" and "however". That's so "the sound is amazing but they hurt my ears" becomes two separate opinions.

Each clause goes three ways. First, a sentence-embedding model, MiniLM, turns it into a vector. UMAP shrinks those vectors down, and HDBSCAN clusters them, so the aspects come out of the data. It found 212 clusters. Second, a RoBERTa sentiment model gives each clause a score from minus one to one. Third, for comparison, the keyword baseline does the same job with TF-IDF and a word list.

Then I count positive and negative clauses per aspect and compute the polarization score.

**[3:20 to 4:00] Slide 5: The two methods and the score**

The polarization score is one minus the absolute difference between positive and negative, divided by their total. A 50/50 split scores one, and if everyone agrees it scores zero. I call an aspect polarized when the smaller side is at least 30 percent.

The baseline is what you'd build without embeddings. Each aspect has a keyword list, the clause goes to the aspect with the highest TF-IDF match, and sentiment is the sum of word scores from the VADER lexicon. The difference is that the semantic side can tell "my ears hurt after an hour" is about comfort without the word comfort in it.

**[4:00 to 4:25] Demo: all headphones**

OK, let's look at the app. This is the view over all 24 products. Each bar is an aspect, green is positive and red is negative, sorted most divided first. Over everything, build is the most split, at 860 positive versus 855 negative. Sound is mostly positive, about 5,500 to 1,700, and comfort is in between.

**[4:25 to 5:00] Demo: Sony WH-CH510**

Now I'll pick the Sony WH-CH510, the 4.5 star one. Look at the top: comfort is the most divided aspect, 86 positive and 88 negative. All the way at the bottom is sound, 256 positive and only 57 negative. So that's the pattern from the proposal on a real product: people generally love the sound, and comfort is split right down the middle. You'd never see that from 4.5 stars.

**[5:00 to 5:30] Demo: comfort examples**

If I pick comfort under "What people actually say", I get the top clusters with their keywords: head and tight, comfortable and wear, and hurt, ears, sore. On the left are the happiest clauses, like "the fit is awesome" and "super comfy". On the right are the unhappy ones, like "they sort of hurt the ears after a long time of wear". You can see it's not noise. People really disagree.

**[5:30 to 5:50] Demo: sound examples**

For sound, the negatives are real sound complaints, like "the sound is absolutely awful". But look at the positive side. A few of them, like "these headphones are great", are really generic praise that got pulled into a sound cluster. That's the cluster naming problem I'll come back to in the results.

**[5:50 to 6:05] Demo: set aside**

Down here are shipping, generic praise, and text that didn't fit anywhere. These get set aside on purpose, so a late delivery doesn't show up as a product flaw.

**[6:05 to 6:15] Demo: clusters**

This tab lists every cluster with its name and top c-TF-IDF words, so you can check what the system actually found.

**[6:15 to 6:30] Demo: semantic vs keyword**

And here's the same product with both methods side by side. The keyword baseline shows comfort as 113 positive versus 56 negative, so mostly happy. The semantic side shows it as an even split. That's the kind of disagreement I wanted to catch.

**[6:30 to 7:10] Slide 6: Evaluation setup and overall numbers**

To evaluate, I drew 200 clauses at random, about 8 per product, and labeled each one by hand with an aspect and a sentiment. I wrote down labeling rules first so I'd be consistent, and I exported the clauses without any model output so I couldn't be nudged by the predictions.

The first result surprised me. At putting a single clause in the right aspect, the keyword baseline actually won: 72 percent accuracy versus 63. When I looked at the mistakes, most come from cluster naming. Clusters of generic praise like "I love these earbuds" got named comfort or sound. For sentiment, the transformer won by a lot: 81 percent versus 62.

**[7:10 to 7:55] Slide 7: Does it catch the disagreements?**

But the real question is whether it catches disagreements. So I counted, per aspect, how many of the positive and negative labeled clauses each method got completely right. The negative side is where keywords fall apart. For comfort complaints, the keyword baseline found 1 out of 11 and the semantic pipeline found 5. For sound complaints, it was 1 out of 8 versus 4.

Then I applied the polarization rule to the labeled set. In the labels, comfort, build, and battery are split, and sound and price are not. The semantic pipeline gets all five right. The keyword baseline calls comfort and build one-sided.

**[7:55 to 8:30] Slide 8: Which part matters**

To be fair about it, I swapped the parts. Keyword aspects with transformer sentiment recovers 44 opinions, versus 47 for the full semantic pipeline and 31 for the full keyword baseline. So honestly, most of the improvement comes from the sentiment model. The clustering adds a smaller bump on top, and it's the only setup that gets every polarized flag right.

**[8:30 to 9:30] Slide 9: Limitations**

There are some real limitations. There are only 200 labels, all from one person, with just 5 shipping and 8 battery examples. Cluster naming is the weak spot, because a cluster gets its name from a few seed sentences I wrote, and generic praise clusters end up with product names. Clause splitting only handles contrast words, so "comfortable, great sound, and good battery" stays one clause. The sentiment model was trained on tweets, not reviews. And the thresholds are judgment calls I didn't tune.

If I kept going, I'd fix naming by letting a clause belong to more than one aspect, add a proper "generic" filter, sweep the clustering settings, and get more labels, ideally from a second person so I can measure agreement.

**[9:30 to 10:00] Slide 10: Wrap-up**

So to wrap up: ranking by polarization instead of the average shows things like "great sound, but comfort is a coin flip" on a 4.5 star product. The semantic pipeline found more of those splits than keyword matching, though mostly because of better sentiment. Everything is on GitHub with instructions, tests, and the labeled data. Thanks for watching.
