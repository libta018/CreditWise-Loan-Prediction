# 🏦 CreditWise Loan Approval Predictor

Streamlit app jo Gradient Boosting model (F1 = 0.912) se loan approval predict karta hai.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)
1. Is folder ko GitHub repo mein push karo (`app.py`, `best_model.pkl`, `feature_names.pkl`, `requirements.txt`).
2. https://share.streamlit.io → New app → repo + `app.py` select → Deploy.
3. Advanced settings mein **Python 3.11** choose karo (model sklearn 1.2.2 se bana hai).

## Files
- `app.py` – Streamlit UI (single applicant form + CSV batch + model info)
- `best_model.pkl`, `feature_names.pkl` – trained model aur feature order
- `requirements.txt` – pinned versions (scikit-learn==1.2.2 zaroori hai)
