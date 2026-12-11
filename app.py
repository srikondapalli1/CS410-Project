"""Streamlit app for browsing where headphone reviewers disagree.

Run:  streamlit run app.py
Needs artifacts/ from scripts/run_pipeline.py (and results/ from
scripts/run_eval.py for the evaluation tab).
"""
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from aspects.aspect_defs import NON_PRODUCT  # noqa: E402
from aspects.polarization import aspect_table  # noqa: E402

st.set_page_config(page_title="Where do reviewers disagree?", layout="wide")


@st.cache_data
def load():
    units = pd.read_parquet(ROOT / "artifacts" / "units.parquet")
    clusters = json.loads((ROOT / "artifacts" / "clusters.json").read_text())
    products = pd.read_csv(ROOT / "data" / "products.csv")
    return units, clusters, products


if not (ROOT / "artifacts" / "units.parquet").exists():
    st.error("No pipeline output found. Run `python scripts/run_pipeline.py` first.")
    st.stop()

units, clusters, products = load()

st.title("Where do headphone reviewers disagree?")
st.caption("Aspects are found by clustering sentence embeddings, then ranked by how split "
           "the sentiment is, not by the average. Data: Amazon Reviews 2023, headphones.")

# Product picker
counts = units.groupby("parent_asin").size()
products["label"] = products.apply(
    lambda r: f"{r['title'][:60]} ({r['average_rating']}★, {counts.get(r['parent_asin'], 0)} clauses)", axis=1)
options = ["All headphones"] + products["label"].tolist()
# ?product=<parent_asin> in the URL preselects a product, handy for sharing a view.
qp = st.query_params.get("product")
start = 0
if qp in set(products.parent_asin):
    start = 1 + products.index[products.parent_asin == qp][0]
choice = st.sidebar.selectbox("Product", options, index=int(start))
if choice == "All headphones":
    view = units
    min_support = 30
else:
    asin = products.loc[products.label == choice, "parent_asin"].iloc[0]
    view = units[units.parent_asin == asin]
    min_support = 10
    row = products[products.parent_asin == asin].iloc[0]
    st.sidebar.markdown(f"**Average rating:** {row['average_rating']} from {row['rating_number']:,} ratings")
    st.sidebar.markdown(f"**Type:** {row['type']}")
st.sidebar.markdown(f"Clauses in view: **{len(view):,}**")
st.sidebar.caption(f"An aspect needs at least {min_support} clearly positive or negative "
                   "clauses to be ranked.")

tab_split, tab_clusters, tab_compare, tab_eval = st.tabs(
    ["Where opinions split", "Discovered clusters", "Semantic vs keyword", "Evaluation"])


def split_chart(table):
    long = table.melt(id_vars="aspect", value_vars=["n_pos", "n_neg"], var_name="side", value_name="clauses")
    long["side"] = long["side"].map({"n_pos": "positive", "n_neg": "negative"})
    return alt.Chart(long).mark_bar().encode(
        y=alt.Y("aspect:N", sort=table["aspect"].tolist(), title=None),
        x=alt.X("clauses:Q", stack="normalize", title="share of opinionated clauses"),
        color=alt.Color("side:N", scale=alt.Scale(domain=["positive", "negative"],
                                                   range=["#3a7d44", "#c0392b"])),
        tooltip=["aspect", "side", "clauses"],
    ).properties(height=40 * len(table) + 40)


def show_table(table):
    show = table[["aspect", "n_clauses", "n_pos", "n_neg", "pos_share", "balance", "mean_score", "polarized"]].copy()
    show.columns = ["aspect", "clauses", "positive", "negative", "% positive", "polarization",
                    "avg sentiment", "polarized?"]
    show["% positive"] = (show["% positive"] * 100).round(0)
    st.dataframe(show.round(2), hide_index=True, use_container_width=True)


with tab_split:
    table = aspect_table(view, "sem_aspect", "sem_label", "sem_score", min_support, NON_PRODUCT)
    ranked = table[table.product_aspect & table.enough_data]
    if ranked.empty:
        st.info("Not enough opinionated clauses for this product.")
    else:
        top = ranked.iloc[0]
        st.subheader("Product aspects, most divided first")
        st.markdown(
            f"Most divided: **{top.aspect}** ({top.n_pos} positive vs {top.n_neg} negative clauses). "
            f"Polarization is 1 for a 50/50 split and 0 when everyone agrees.")
        st.altair_chart(split_chart(ranked), use_container_width=True)
        show_table(ranked)

        st.subheader("What people actually say")
        aspects = ranked["aspect"].tolist()
        qa = st.query_params.get("aspect")
        aspect = st.selectbox("Aspect", aspects, index=aspects.index(qa) if qa in aspects else 0)
        sub = view[view.sem_aspect == aspect]
        # Show keywords for the aspect's biggest clusters in this view only;
        # listing every small cluster's words is mostly noise.
        sim = {c["cluster"]: c["name_similarity"] for c in clusters}
        kw = {c["cluster"]: c["keywords"] for c in clusters}
        top_clusters = sub.groupby("cluster").size().sort_values(ascending=False).head(3).index
        st.caption("Top clusters for this aspect, with c-TF-IDF keywords: " + " | ".join(
            f"#{c}: {', '.join(kw.get(c, [])[:5])}" for c in top_clusters if c != -1))
        # Prefer clusters that clearly match the aspect name for the examples, so
        # a loosely named cluster of general praise does not fill the list.
        core = sub[sub.cluster.map(sim).fillna(0) >= 0.6]
        if (core.sem_label != "mixed").sum() >= 10:
            sub = core
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Most positive**")
            for t in sub.nlargest(8, "sem_score")["text"]:
                st.markdown(f"- {t}")
        with c2:
            st.markdown("**Most negative**")
            for t in sub.nsmallest(8, "sem_score")["text"]:
                st.markdown(f"- {t}")

    aside = table[~table.product_aspect]
    with st.expander("Set aside: shipping, generic praise, and unclustered text"):
        st.caption("These are not properties of the headphones, so they are not ranked with the "
                   "aspects above. Shipping complaints stay here instead of looking like a product flaw.")
        show_table(aside)
        for name in ("shipping", "general"):
            ex = view[view.sem_aspect == name]["text"].head(5).tolist()
            if ex:
                st.markdown(f"**{name} examples:** " + " / ".join(ex))

with tab_clusters:
    st.markdown("Every cluster HDBSCAN found, with the aspect name it got (from comparing its "
                "centroid to a few seed phrases) and its top c-TF-IDF words.")
    cdf = pd.DataFrame(clusters)
    in_view = view.groupby("cluster").size()
    cdf["clauses in view"] = cdf["cluster"].map(in_view).fillna(0).astype(int)
    cdf["keywords"] = cdf["keywords"].map(lambda k: ", ".join(k))
    cdf["example"] = cdf["examples"].map(lambda e: e[0] if e else "")
    st.dataframe(cdf[["cluster", "aspect", "size", "clauses in view", "name_similarity", "keywords", "example"]]
                 .sort_values(["aspect", "size"], ascending=[True, False]),
                 hide_index=True, use_container_width=True)
    st.caption(f"Clauses that stayed noise (cluster -1, shown as 'other'): {(view.cluster == -1).mean():.0%}")

with tab_compare:
    st.markdown("The same ranking computed two ways. Left: embeddings + clustering + transformer "
                "sentiment. Right: TF-IDF keyword matching + sentiment lexicon.")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Semantic**")
        show_table(aspect_table(view, "sem_aspect", "sem_label", "sem_score", min_support, NON_PRODUCT)
                   .query("product_aspect and enough_data"))
    with c2:
        st.markdown("**Keyword baseline**")
        show_table(aspect_table(view, "kw_aspect", "kw_label", "kw_score", min_support, NON_PRODUCT)
                   .query("product_aspect and enough_data"))
    st.markdown("**Clauses where the methods pick different product aspects**")
    diff = view[(view.sem_eval_aspect != view.kw_eval_aspect)]
    st.dataframe(diff[["text", "sem_aspect", "kw_aspect", "sem_label", "kw_label"]].head(200),
                 hide_index=True, use_container_width=True)
    st.caption(f"{len(diff):,} of {len(view):,} clauses ({len(diff) / max(len(view), 1):.0%}) "
               "get a different aspect from the two methods.")

with tab_eval:
    md = ROOT / "results" / "eval_results.md"
    if md.exists():
        st.markdown(md.read_text())
    else:
        st.info("Run `python scripts/run_eval.py` to fill this tab.")
