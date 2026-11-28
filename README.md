<div align="center">

# 🏦 CreditWise Loan Approval Predictor

**Machine Learning se loan decision, 1 second se kam mein.**
Enter an applicant's details → get *Approved / Rejected*, an approval probability and a risk level.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2.2-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![Accuracy](https://img.shields.io/badge/Accuracy-91%25-brightgreen)
![F1](https://img.shields.io/badge/F1--score-0.912-brightgreen)

### 🔗 [Live Demo → YOUR-APP-LINK.streamlit.app](https://creditwise-loan-approval-ml.streamlit.app/)

</div>

---

## 📌 The Problem

SecureTrust Bank (a fictional mid-sized Indian lender) reviews hundreds of loan applications every day **by hand**. That causes two expensive mistakes:

1. ❌ **Good customers get rejected** → lost business.
2. ❌ **Risky customers get approved** → financial loss.

**Goal:** build an ML system that reads an application and predicts *Approved* or *Rejected* **before** a human officer does the final check.

---

## 🏆 Results at a Glance

| Metric | Value |
|---|---|
| 🎯 Accuracy | **91.0%** (182 of 200 test applicants correct) |
| ⚖️ Weighted F1-score | **0.912** |
| ✅ Approved applicants caught (recall) | **97%** (58 of 60) |
| 🛡️ Rejections that were truly risky (precision) | **98%** (124 of 126) |
| 🧪 Models compared | **9** |
| 🧮 Input features used by the model | **27** |

> **In plain words:** out of 60 genuinely good applicants in the test set, the model wrongly rejected only **2** (3.3%). Out of 140 risky applicants, it correctly rejected **124** (88.6%).

### Confusion Matrix (200 test applicants)

|  | Predicted: Rejected | Predicted: Approved |
|---|:---:|:---:|
| **Actually Rejected** (140) | ✅ **124** | ⚠️ 16 |
| **Actually Approved** (60) | ❌ 2 | ✅ **58** |

| Class | Precision | Recall | F1 | Support |
|---|:---:|:---:|:---:|:---:|
| Rejected (0) | 0.98 | 0.89 | 0.93 | 140 |
| Approved (1) | 0.78 | 0.97 | 0.87 | 60 |

---

## 🥊 Model Battle: 9 Models, 1 Winner

All models were trained on the same 800 applicants and tested on the same 200 unseen ones.

| Rank | Model | Accuracy | F1-score |
|:---:|---|:---:|:---:|
| 🥇 | **Gradient Boosting** | **0.910** | **0.912** |
| 🥈 | Random Forest | 0.905 | 0.907 |
| 🥉 | Decision Tree | 0.895 | 0.895 |
| 4 | AdaBoost | 0.885 | 0.887 |
| 5 | MLP Neural Network | 0.825 | 0.828 |
| 6 | SVM (RBF) | 0.815 | 0.821 |
| 7 | Logistic Regression | 0.815 | 0.819 |
| 8 | Gaussian Naive Bayes | 0.800 | 0.801 |
| 9 | KNN (k=5) | 0.745 | 0.744 |

**Takeaway:** Gradient Boosting beats Logistic Regression, Naive Bayes and KNN by roughly **10–17 percentage points** of accuracy. Tabular loan data with mixed numeric and categorical features is exactly where boosting shines.

---

## 📊 The Data

| Item | Value |
|---|---|
| Applicants | **1,000** |
| Raw columns | 18 features + 1 target (`Loan_Approved`) |
| Missing values | ~**5%** per column (950 of 1,000 filled) → mean / most-frequent imputation |
| Train / Test split | **800 / 200** (80/20, stratified, `random_state=42`) |
| Class balance (test) | 140 Rejected (70%) · 60 Approved (30%) |

**What the numbers look like:**

| Feature | Min | Average | Max |
|---|---:|---:|---:|
| Age | 21 | 40 | 59 |
| Applicant monthly income | 2,009 | 10,853 | 19,988 |
| Credit score | 550 | 676 | 799 |
| DTI ratio (debt-to-income) | 0.10 | 0.35 | 0.60 |
| Loan amount | 1,015 | 20,523 | 39,995 |
| Loan term (months) | 12 | 48 | 84 |

---

## 🛠️ How It Was Built

```
Raw CSV (1,000 rows)
   │
   ├─ 1. Impute missing values      (mean for numbers, most-frequent for categories)
   ├─ 2. Encode categories          (Label: Education · One-Hot: 6 columns, drop-first)
   ├─ 3. Engineer features          (Credit_Score², DTI_Ratio²  → replace raw versions)
   ├─ 4. Split 80 / 20              (stratified)
   ├─ 5. Train & compare 9 models   (Accuracy, Precision, Recall, F1)
   └─ 6. Save best model            (best_model.pkl + feature_names.pkl)
                │
                ▼
        Streamlit app  →  user input → same preprocessing → prediction
```

**27 model features** = 9 numeric + 1 education flag + 15 one-hot columns + 2 squared features.

---

## ✨ App Features

| Tab | What you get |
|---|---|
| 🧍 **Single Applicant** | 18-field form → Approved/Rejected, approval probability (0–1), progress-bar gauge, risk level, feature details, **downloadable CSV report** |
| 📂 **Batch (CSV)** | Upload a CSV of many applicants → predictions for all rows → **download results** + summary chart |
| 📊 **Model Info** | Full 9-model comparison table |

**Risk levels (based on approval probability):**

| Probability | Risk |
|---|---|
| ≥ 0.70 | 🟢 Low |
| 0.40 – 0.69 | 🟠 Medium |
| < 0.40 | 🔴 High |

### Try these two cases

| | Credit Score | DTI Ratio | Expected |
|---|:---:|:---:|---|
| Strong applicant | 780 | 0.15 | ✅ Approved (~0.94) |
| Weak applicant | 637 | 0.53 | ❌ Rejected (~0.002) |

---

## 🚀 Run It Yourself

```bash
git clone https://github.com/libta018/CreditWise-Loan-Prediction.git
cd CreditWise-Loan-Prediction
pip install -r requirements.txt
streamlit run app.py
```

> ⚠️ Use **Python 3.11**. The model was pickled with `scikit-learn==1.2.2`; newer versions can't load it.

## 📁 Project Structure

```
CreditWise-Loan-Prediction/
├── app.py                  # Streamlit app (UI + preprocessing + prediction)
├── best_model.pkl          # Trained Gradient Boosting model
├── feature_names.pkl       # Exact feature order used in training
├── loan_approval_data.csv  # Dataset (also handy to test the Batch tab)
├── requirements.txt        # Pinned dependencies
└── .streamlit/config.toml  # Dark theme
```

---

## ⚠️ Honest Limitations

- **Small dataset (1,000 rows)**: results may not generalise to a real bank's portfolio.
- **16 risky applicants were approved** (precision for "Approved" is 0.78). In real lending this is the costlier error, so a stricter probability threshold could be used.
- Missing values were imputed **before** the train/test split, which can make test scores slightly optimistic.
- This is a **learning project**: not a substitute for real credit underwriting or legal/fair-lending review.

## 🔮 Future Ideas

- Hyper-parameter tuning (GridSearch / Optuna) and cross-validation
- SHAP explanations: *why* was this loan rejected?
- Adjustable approval threshold in the app
- Handle class imbalance with SMOTE or class weights

---

<div align="center">

**Built with ❤️ by [Mohammed Talib](https://github.com/libta018)**
If you liked this, drop a ⭐ on the repo!

</div>
