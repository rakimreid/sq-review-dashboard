"""Prepare the analyzed review export for the Streamlit dashboard.

Run once, locally:
    python prepare_data.py singapore_airlines_reviews_analyzed.xlsx

Input : the Excel file exported from the analysis notebook
        (BERTopic topics, BERT and VADER sentiment, star rating, date).
Output: data/reviews.csv.gz, a small compressed file the app loads quickly.
"""
import sys
from pathlib import Path

import pandas as pd

# Plain-language topic names. The export labels topics 0 and 1 both as
# "General Positive Experience", so they get a short qualifier here.
TOPIC_LABELS = {
    0: "General positive: overall",
    1: "General positive: comfort & cleanliness",
    2: "Business / premium class",
    3: "Food",
    4: "Complaints & cancellations",
}

KEEP = [
    "Primary_Key", "clean_review", "topic", "topic_name", "bert_stars",
    "bert_confidence", "bert_sentiment", "sentiment_label", "rating_label",
    "rating", "published_date", "helpful_votes",
]


def main(src: str, dst: str = "data/reviews.csv.gz") -> None:
    df = pd.read_excel(src, usecols=KEEP)

    # Basic checks: fail loudly if the export is not what the app expects.
    assert len(df) > 0, "No rows in the export"
    assert df["rating"].between(1, 5).all(), "Ratings outside 1-5"
    assert set(df["topic"].unique()) <= set(TOPIC_LABELS), "Unexpected topic IDs"

    df["topic_label"] = df["topic"].map(TOPIC_LABELS)
    df["year"] = pd.to_datetime(df["published_date"], utc=True).dt.year
    df["clean_review"] = df["clean_review"].fillna("").astype(str)
    # Normalise the sentiment labels so string comparisons are reliable.
    for col in ["bert_sentiment", "sentiment_label", "rating_label"]:
        df[col] = df[col].str.lower().str.strip()

    df = df.drop(columns=["published_date"])
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst, index=False, compression="gzip")
    print(f"Wrote {len(df):,} rows to {dst}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "singapore_airlines_reviews_analyzed.xlsx")
