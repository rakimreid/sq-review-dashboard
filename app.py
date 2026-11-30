"""Singapore Airlines Customer Experience dashboard.

Stakeholder: VP, Customer Experience, Singapore Airlines (realistic stakeholder).
Decision:    which customer pain point gets next year's service-recovery and
             product budget first?

The tabs follow the presentation storyboard:
    1. Health check -> 2. Where it hurts -> 3. Why -> 4. Recommendation
"""
import re
from collections import Counter

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------- settings
st.set_page_config(page_title="Singapore Airlines CX Dashboard", page_icon="✈️", layout="wide")

NAVY, MAGENTA, GOLD, GRAY, GREEN = "#14213D", "#B0245E", "#D9A21B", "#A7B0C0", "#2E8B6E"
PROBLEM_TOPICS = ["Food", "Complaints & cancellations"]
TOPIC_ORDER = [
    "General positive: overall",
    "General positive: comfort & cleanliness",
    "Business / premium class",
    "Food",
    "Complaints & cancellations",
]
STOPWORDS = set("""
a about above after again against all also am an and any are as at be because been before being below
between both but by can could did do does doing down during each even few for from further get got had has
have having he her here hers him his how i if in into is it its itself just let me more most my no nor not now
of off on once only or other our ours out over own same she should so some such than that the their theirs them
then there these they this those through to too under until up very was we were what when where which while who
whom why will with would you your yours one also us im ive dont didnt wasnt get got go went flight flights airline
airlines singapore sq sia fly flew flying trip travel time would could really back still like well made way even
""".split())


def style(fig, height=380):
    """One chart style for the whole app: same font, colours and quiet axes."""
    fig.update_layout(
        height=height, margin=dict(l=10, r=30, t=50, b=10), plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="Calibri, Arial, sans-serif", size=13, color="#4A5468"),
        title_font=dict(size=16, color=NAVY), showlegend=False,
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False)
    return fig


# ---------------------------------------------------------------- data
@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv("data/reviews.csv.gz")
    df["topic_label"] = pd.Categorical(df["topic_label"], categories=TOPIC_ORDER, ordered=True)
    return df


def topic_summary(d: pd.DataFrame) -> pd.DataFrame:
    """Reviews, % positive (BERT), avg BERT stars and share of negatives per topic."""
    neg_total = (d["bert_sentiment"] == "negative").sum()
    out = d.groupby("topic_label", observed=True).agg(
        reviews=("topic", "size"),
        pct_positive=("bert_sentiment", lambda x: (x == "positive").mean() * 100),
        avg_bert_stars=("bert_stars", "mean"),
        avg_rating=("rating", "mean"),
        negatives=("bert_sentiment", lambda x: (x == "negative").sum()),
    )
    out["share_reviews"] = out["reviews"] / out["reviews"].sum() * 100
    out["share_negatives"] = out["negatives"] / max(neg_total, 1) * 100
    return out.reset_index()


def distinctive_words(d: pd.DataFrame, base: pd.DataFrame, n=12, min_count=15) -> pd.DataFrame:
    """Words over-represented in `d` compared with `base` (simple frequency lift)."""
    def counts(texts):
        c = Counter()
        for t in texts:
            c.update(w for w in re.findall(r"[a-z]{3,}", t) if w not in STOPWORDS)
        return c
    c_sel, c_base = counts(d["clean_review"]), counts(base["clean_review"])
    tot_sel, tot_base = sum(c_sel.values()) or 1, sum(c_base.values()) or 1
    rows = [
        (w, k, (k / tot_sel) / ((c_base[w] + 1) / tot_base))
        for w, k in c_sel.items() if k >= min_count
    ]
    return pd.DataFrame(rows, columns=["word", "count", "lift"]).sort_values("lift", ascending=False).head(n)


df_all = load_data()

# ---------------------------------------------------------------- sidebar filters
st.sidebar.header("Filters")
years = sorted(df_all["year"].unique())
yr = st.sidebar.select_slider("Review year", options=years, value=(years[0], years[-1]))
topics_sel = st.sidebar.multiselect("Topic", TOPIC_ORDER, default=TOPIC_ORDER)
stars_sel = st.sidebar.multiselect("Star rating", [1, 2, 3, 4, 5], default=[1, 2, 3, 4, 5])
st.sidebar.caption(
    "Filters apply to tabs 1–3. The recommendation tab always uses all 10,000 reviews "
    "so its baselines don't change."
)

df = df_all[
    df_all["year"].between(*yr)
    & df_all["topic_label"].isin(topics_sel)
    & df_all["rating"].isin(stars_sel)
]

# ---------------------------------------------------------------- header
st.title("Singapore Airlines Customer Experience")
st.markdown(
    "**Decision for the VP, Customer Experience:** which customer pain point should get next year's "
    "service-recovery and product budget first?  \n"
    f"Showing **{len(df):,}** of {len(df_all):,} reviews ({yr[0]}–{yr[1]})."
)
if df.empty:
    st.warning("No reviews match these filters. Widen the filters in the sidebar.")
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs(["1 · Health check", "2 · Where it hurts", "3 · Why", "4 · Recommendation"])

# ================================================================ 1. Health check
with tab1:
    pos_stars = (df["rating_label"] == "positive").mean() * 100
    pos_bert = (df["bert_sentiment"] == "positive").mean() * 100
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Reviews", f"{len(df):,}", border=True)
    c2.metric("Average rating", f"{df['rating'].mean():.2f} ★", help=f"Median {df['rating'].median():.0f} ★", border=True)
    c3.metric("4–5★ reviews", f"{pos_stars:.1f}%", help="Share of reviews rated 4 or 5 stars", border=True)
    c4.metric("Positive text (BERT)", f"{pos_bert:.1f}%", help="Share of reviews the BERT model reads as positive", border=True)

    left, right = st.columns(2)
    with left:
        rc = df["rating"].value_counts().reindex([1, 2, 3, 4, 5], fill_value=0).reset_index()
        rc.columns = ["stars", "reviews"]
        rc["group"] = rc["stars"].map(lambda s: "4–5★" if s >= 4 else "1–3★")
        fig = px.bar(rc, x="stars", y="reviews", color="group", text="reviews",
                     color_discrete_map={"4–5★": NAVY, "1–3★": MAGENTA}, title="Star ratings")
        fig.update_traces(texttemplate="%{text:,}", textposition="outside", cliponaxis=False)
        fig.update_xaxes(tickvals=[1, 2, 3, 4, 5], ticktext=["1★", "2★", "3★", "4★", "5★"], title=None)
        fig.update_yaxes(visible=False)
        st.plotly_chart(style(fig))
    with right:
        yearly = df.groupby("year").agg(avg_rating=("rating", "mean"), reviews=("rating", "size")).reset_index()
        fig = go.Figure()
        fig.add_bar(x=yearly["year"], y=yearly["reviews"], name="Reviews", marker_color=GRAY, yaxis="y2", opacity=0.5)
        fig.add_scatter(x=yearly["year"], y=yearly["avg_rating"], name="Average rating", mode="lines+markers+text",
                        text=yearly["avg_rating"].round(2), textposition="top center",
                        line=dict(color=NAVY, width=3), marker=dict(size=8))
        fig.update_layout(title="Average rating by year (bars = number of reviews)",
                          yaxis=dict(range=[1, 5.4], title=None, showticklabels=False),
                          yaxis2=dict(overlaying="y", side="right", showgrid=False, title=None, showticklabels=False,
                                      range=[0, yearly["reviews"].max() * 2.4]))
        if 2021 in set(yearly["year"]):
            fig.add_vrect(x0=2020.5, x1=2023.5, fillcolor=MAGENTA, opacity=0.06, line_width=0,
                          annotation_text="COVID-19 era", annotation_position="top left")
        fig.update_xaxes(dtick=1)
        st.plotly_chart(style(fig))
    st.caption(
        "Ratings fall sharply from 2021, when review volume also collapses (85 reviews in 2021). "
        "The timing matches COVID-19 disruption, but this view shows correlation, not cause."
    )

# ================================================================ 2. Where it hurts
with tab2:
    ts = topic_summary(df).sort_values("pct_positive")
    colors = [MAGENTA if t in PROBLEM_TOPICS else GRAY for t in ts["topic_label"]]
    left, right = st.columns([3, 2])
    with left:
        fig = go.Figure(go.Bar(
            y=ts["topic_label"].astype(str), x=ts["pct_positive"], orientation="h", marker_color=colors,
            text=[f"{p:.1f}%  ({s:.2f}★)" for p, s in zip(ts["pct_positive"], ts["avg_bert_stars"])],
            textposition="outside", cliponaxis=False,
        ))
        fig.update_layout(title="% of reviews BERT reads as positive (avg. BERT stars), worst first")
        fig.update_xaxes(visible=False, range=[0, 115])
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(style(fig, 400))
    with right:
        long = ts.melt(id_vars="topic_label", value_vars=["share_reviews", "share_negatives"],
                       var_name="measure", value_name="pct")
        long["measure"] = long["measure"].map({"share_reviews": "Share of all reviews",
                                               "share_negatives": "Share of negative reviews"})
        fig = px.bar(long, x="pct", y="topic_label", color="measure", barmode="group", orientation="h",
                     text=long["pct"].round(0), title="Where the negative reviews come from (%)",
                     color_discrete_map={"Share of all reviews": GRAY, "Share of negative reviews": MAGENTA},
                     category_orders={"topic_label": list(ts["topic_label"].astype(str))})
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_xaxes(visible=False)
        fig.update_yaxes(title=None)
        fig = style(fig, 400)
        fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.08, title=None))
        st.plotly_chart(fig)

    prob = ts[ts["topic_label"].isin(PROBLEM_TOPICS)]
    if len(prob) == 2 and len(ts) > 2:
        st.info(
            f"**{' and '.join(prob['topic_label'].astype(str))}** make up "
            f"**{prob['share_reviews'].sum():.0f}%** of the reviews shown but "
            f"**{prob['share_negatives'].sum():.0f}%** of the negative ones."
        )
    with st.expander("Topic table"):
        show = ts[["topic_label", "reviews", "pct_positive", "avg_bert_stars", "avg_rating", "share_negatives"]]
        st.dataframe(show, hide_index=True, column_config={
            "topic_label": "Topic", "reviews": st.column_config.NumberColumn("Reviews", format="%d"),
            "pct_positive": st.column_config.NumberColumn("% positive (BERT)", format="%.1f%%"),
            "avg_bert_stars": st.column_config.NumberColumn("Avg BERT stars", format="%.2f"),
            "avg_rating": st.column_config.NumberColumn("Avg star rating", format="%.2f"),
            "share_negatives": st.column_config.NumberColumn("Share of negatives", format="%.1f%%"),
        })

# ================================================================ 3. Why
with tab3:
    st.subheader("What negative reviewers say, by topic")
    focus = st.selectbox("Topic", [t for t in TOPIC_ORDER if t in topics_sel] or TOPIC_ORDER,
                         index=len([t for t in TOPIC_ORDER if t in topics_sel]) - 1 if topics_sel else 4)
    neg_focus = df[(df["topic_label"] == focus) & (df["bert_sentiment"] == "negative")]
    left, right = st.columns([1, 1])
    with left:
        if len(neg_focus) >= 30:
            words = distinctive_words(neg_focus, df_all)
            fig = px.bar(words.sort_values("lift"), x="lift", y="word", orientation="h",
                         text=words.sort_values("lift")["count"], color_discrete_sequence=[MAGENTA],
                         title="Words over-represented in these negative reviews")
            fig.update_traces(texttemplate="%{text} mentions", textposition="outside", cliponaxis=False)
            fig.update_xaxes(visible=False, range=[0, words["lift"].max() * 1.5])
            fig.update_yaxes(title=None)
            st.plotly_chart(style(fig, 420))
            st.caption("Ranked by how much more often the word appears here than in all reviews.")
        else:
            st.write("Fewer than 30 negative reviews in this selection: widen the filters to see words.")
    with right:
        st.markdown(f"**Read the reviews** ({len(neg_focus):,} negative reviews in this topic)")
        term = st.text_input("Search within these reviews", placeholder="e.g. refund, rice, seat")
        view = neg_focus
        if term:
            view = view[view["clean_review"].str.contains(term.lower(), regex=False)]
        st.dataframe(
            view.sort_values("helpful_votes", ascending=False)[["rating", "bert_stars", "helpful_votes", "year", "clean_review"]],
            hide_index=True, height=380,
            column_config={"rating": "Stars", "bert_stars": "BERT ★", "helpful_votes": "Helpful",
                           "year": st.column_config.NumberColumn("Year", format="%d"),
                           "clean_review": st.column_config.TextColumn("Review", width="large")},
        )

    st.subheader("Can we trust the sentiment models?")
    truth = df["rating_label"]
    acc_bert = (df["bert_sentiment"] == truth).mean() * 100
    two_way = df["sentiment_label"].isin(["positive", "negative"])
    acc_vader = (df.loc[two_way, "sentiment_label"] == truth[two_way]).mean() * 100
    m1, m2, m3 = st.columns(3)
    m1.metric("BERT agreement with stars", f"{acc_bert:.1f}%", border=True)
    m2.metric("VADER agreement with stars", f"{acc_vader:.1f}%", help="Neutral VADER labels excluded", border=True)
    mixed = ((df["rating_label"] == "positive") & (df["bert_sentiment"] == "negative")).sum()
    m3.metric("4–5★ reviews that read negative", f"{mixed:,}",
              help="Usually mixed reviews: 'the crew was great, but the food…'", border=True)
    st.caption("Truth proxy: 4–5★ = positive, 1–3★ = negative.")

# ================================================================ 4. Recommendation
with tab4:
    base = topic_summary(df_all).set_index("topic_label")
    food, comp = base.loc["Food"], base.loc["Complaints & cancellations"]
    st.subheader("Fix complaints & cancellations first, then food")
    st.markdown(
        f"These two topics are **{food['share_reviews'] + comp['share_reviews']:.0f}%** of reviews but "
        f"**{food['share_negatives'] + comp['share_negatives']:.0f}%** of negative reviews (all 10,000 reviews)."
    )
    a, b, c = st.columns(3)
    with a.container(border=True):
        st.markdown("#### 1 · Rebuild disruption recovery")
        st.write("Proactive rebooking and a published reply-and-refund time standard for cancelled flights.")
        st.markdown(f"**Owner:** Customer Service & Disruption Management  \n"
                    f"**Watch:** % positive, Complaints & cancellations  \n"
                    f"**Baseline:** {comp['pct_positive']:.1f}% ({comp['avg_bert_stars']:.2f}★)")
    with b.container(border=True):
        st.markdown("#### 2 · Fix the food experience")
        st.write("Review meal choice, availability and special meals on the routes named in negative reviews.")
        st.markdown(f"**Owner:** Inflight Services (catering)  \n"
                    f"**Watch:** % positive, Food  \n"
                    f"**Baseline:** {food['pct_positive']:.1f}% ({food['avg_bert_stars']:.2f}★)")
    with c.container(border=True):
        st.markdown("#### 3 · Monitor monthly")
        st.write("Refresh this dashboard each month so the VP can see whether actions 1 and 2 work.")
        st.markdown(f"**Owner:** CX Analytics team  \n"
                    f"**Watch:** share of 4–5★ reviews  \n"
                    f"**Baseline:** {(df_all['rating_label'] == 'positive').mean() * 100:.1f}%")

    st.markdown("#### What-if: set targets and see the effect on overall sentiment")
    s1, s2 = st.columns(2)
    t_comp = s1.slider("Target % positive: Complaints & cancellations", 0, 100, 25)
    t_food = s2.slider("Target % positive: Food", 0, 100, 50)
    now = (df_all["bert_sentiment"] == "positive").mean() * 100
    gain = (comp["reviews"] * (t_comp - comp["pct_positive"]) + food["reviews"] * (t_food - food["pct_positive"])) / len(df_all)
    w1, w2 = st.columns(2)
    w1.metric("Overall % positive (BERT), today", f"{now:.1f}%", border=True)
    w2.metric("Overall % positive if targets are met", f"{now + gain:.1f}%", delta=f"{gain:+.1f} pts", border=True)
    st.caption("Targets are proposals for the stakeholder to confirm. The estimate assumes every other topic stays the same.")

    with st.expander("Assumptions and limitations"):
        st.markdown("""
- **Stars are a fair truth proxy.** 3★ is counted as negative; a different cut-off changes the percentages.
- **Reviewers are self-selected.** Very happy and very unhappy customers are over-represented.
- **Other explanations can't be ruled out.** Food scores may reflect cabin class, route or aircraft, not food alone.
- **The BERT model was trained on product reviews**, not airline reviews.
- **The COVID-19 drop is correlational**, and 2021 has only 85 reviews.
- **Next analysis:** split topics by cabin class and route, trend by quarter, and link to on-time and cancellation data.
""")
    with st.expander("How this dashboard was designed (course concepts)"):
        st.markdown("""
- **User-centric design:** built around one stakeholder and one decision; topics use plain-language names instead of model IDs.
- **Business intelligence:** KPIs first, then drill-down from topic to the reviews themselves; every action has an owner, metric and baseline.
- **Storytelling with data:** tabs follow the storyboard (health check → where it hurts → why → act); charts are sorted worst-first.
- **Data visualization:** one colour (magenta) marks the problem topics; bars instead of pies or word clouds for precise comparison; direct labels instead of gridlines.
""")

st.caption("Data: 10,000 Singapore Airlines customer reviews (Kaggle). Models: BERTopic, nlptown BERT sentiment, VADER. Built by Rakim Reid.")
