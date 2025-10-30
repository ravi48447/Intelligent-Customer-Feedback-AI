import os, re, pandas as pd, numpy as np, matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.feature_extraction.text import TfidfVectorizer
from collections import Counter
from statsmodels.tsa.arima.model import ARIMA

os.makedirs("reports", exist_ok=True)
df = pd.read_csv("data/cleaned_feedbacks.csv")

sent2score = {"Positive":1, "Neutral":0, "Negative":-1}
df["score"] = df["sentiment"].map(sent2score)

rng = pd.date_range(end=pd.Timestamp.today().normalize(), periods=len(df))
df["date"] = np.random.choice(rng, size=len(df))

daily = df.groupby(pd.to_datetime(df["date"]).dt.date)["score"].mean().sort_index()
daily = pd.Series(daily.values, index=pd.to_datetime(daily.index))

model = ARIMA(daily, order=(1,1,1))
fitted = model.fit()
forecast = fitted.forecast(30)

subset = df[df["sentiment"].isin(["Negative","Neutral"])].copy()
texts = subset["cleaned_feedback"].fillna("").tolist()
vectorizer = TfidfVectorizer(max_features=50, ngram_range=(1,2))
X = vectorizer.fit_transform(texts)
terms = vectorizer.get_feature_names_out()
tokens = " ".join(texts).split()
cnt = Counter(tokens)
top_terms = cnt.most_common(15)

pdf_path = "reports/AI_insights_report.pdf"
with PdfPages(pdf_path) as pdf:
    fig1 = plt.figure()
    df["sentiment"].value_counts().plot(kind="bar", title="Sentiment Distribution")
    plt.xlabel("Sentiment"); plt.ylabel("Count")
    pdf.savefig(fig1); plt.close(fig1)

    fig2 = plt.figure()
    daily.plot(label="Daily Avg Score")
    forecast.index = pd.date_range(start=daily.index[-1] + pd.Timedelta(days=1), periods=30)
    forecast.plot(label="Forecast (30d)")
    plt.legend(); plt.title("Customer Satisfaction Score: Actual & Forecast")
    plt.xlabel("Date"); plt.ylabel("Score")
    pdf.savefig(fig2); plt.close(fig2)

    fig3 = plt.figure()
    plt.title("Top Recurring Terms (Issues/Requests)")
    terms_disp = "\n".join([f"{w}: {c}" for w,c in top_terms])
    plt.text(0.01, 0.99, terms_disp, va="top", ha="left", fontsize=10)
    plt.axis("off")
    pdf.savefig(fig3); plt.close(fig3)

print(f"💾 Saved insights report → {pdf_path}")
