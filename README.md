# Singapore Airlines Customer Experience Dashboard

An interactive Streamlit dashboard built on 10,000 Singapore Airlines customer reviews. It uses BERTopic topics, BERT sentiment and VADER sentiment.

**Live app:** https://YOUR-APP-NAME.streamlit.app  ← replace this after you deploy

## Business case
- **Stakeholder:** VP, Customer Experience, Singapore Airlines (realistic stakeholder)
- **Decision:** which customer pain point gets next year's service-recovery and product budget first?
- **Storyboard (one tab each):** Health check → Where it hurts → Why → Recommendation

## Files
| File | Purpose |
|---|---|
| `app.py` | The Streamlit dashboard |
| `prepare_data.py` | Converts the notebook's Excel export into `data/reviews.csv.gz` |
| `data/reviews.csv.gz` | Prepared data the app reads |
| `requirements.txt` | Python packages for Streamlit Community Cloud |
| `.streamlit/config.toml` | Colour theme |

## Run locally
```bash
pip install -r requirements.txt
python prepare_data.py singapore_airlines_reviews_analyzed.xlsx   # only if the data changes (needs openpyxl)
streamlit run app.py
```

## Methods
- **Topics:** BERTopic using all-MiniLM-L6-v2 embeddings, UMAP and K-Means (k = 5)
- **Sentiment:** nlptown/bert-base-multilingual-uncased-sentiment (agrees with star ratings 90.6% of the time) and VADER (87.3%)
- **Truth proxy:** 4–5★ counts as positive, 1–3★ as negative
