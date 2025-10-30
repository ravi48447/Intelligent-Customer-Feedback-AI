# Intelligent Customer Feedback Analysis System using AI

## Setup & Run
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

python data_preprocessing.py
python train_sentiment.py
python summarization_demo.py
python insights_report.py

streamlit run app.py
```

## Deliverables
- **data_preprocessing.py** → `data/cleaned_feedbacks.csv`
- **train_sentiment.py** → `models/sentiment_model/` + `models/sentiment_model.pkl`
- **summarization_demo.py** (summarization demo)
- **insights_report.py** → `reports/AI_insights_report.pdf`
- **app.py** (Streamlit web app)

All outputs and code included for submission.
