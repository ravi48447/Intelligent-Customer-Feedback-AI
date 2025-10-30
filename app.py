import os, json, pandas as pd, streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

st.set_page_config(page_title="Intelligent Customer Feedback Analysis", layout="wide")
st.title("🧠 Intelligent Customer Feedback Analysis System")

@st.cache_resource
def load_model():
    model_dir = "models/sentiment_model"
    tok = AutoTokenizer.from_pretrained(model_dir)
    mdl = AutoModelForSequenceClassification.from_pretrained(model_dir)
    with open(os.path.join(model_dir, "label_map.json"), "r") as f:
        maps = json.load(f)
    id2label = {int(k):v for k,v in maps["id2label"].items()}
    return tok, mdl, id2label

def predict_sentiment(texts, tokenizer, model, id2label):
    inputs = tokenizer(texts, truncation=True, padding=True, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
        preds = torch.argmax(logits, dim=-1).cpu().numpy().tolist()
    return [id2label[p] for p in preds]

tok, mdl, id2label = load_model()

uploaded = st.file_uploader("Upload cleaned CSV (columns: cleaned_feedback, sentiment optional)", type=["csv"])
if uploaded:
    df = pd.read_csv(uploaded)
else:
    st.info("No file uploaded. Loading demo dataset from data/cleaned_feedbacks.csv")
    df = pd.read_csv("data/cleaned_feedbacks.csv")

st.subheader("Preview")
st.dataframe(df.head(20))

if st.button("Run Sentiment Inference"):
    with st.spinner("Predicting sentiments..."):
        texts = df["cleaned_feedback"].astype(str).tolist()
        preds = predict_sentiment(texts, tok, mdl, id2label)
        df["predicted_sentiment"] = preds
    st.success("Done!")
    st.dataframe(df.head(30))

    st.subheader("Visualization")
    col1, col2 = st.columns(2)
    with col1:
        st.bar_chart(df["predicted_sentiment"].value_counts())
    with col2:
        if "sentiment" in df.columns:
            st.bar_chart(df["sentiment"].value_counts())

    st.download_button("Download predictions as CSV", df.to_csv(index=False).encode("utf-8"), "predictions.csv", "text/csv")
