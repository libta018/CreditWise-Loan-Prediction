import os
from datetime import datetime

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="CreditWise Loan System", page_icon="🏦", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(BASE_DIR, "best_model.pkl"))
    feature_names = joblib.load(os.path.join(BASE_DIR, "feature_names.pkl"))
    return model, feature_names


model, feature_names = load_artifacts()

# --- Training-time encoding (same as notebook) -------------------------------
# LabelEncoder  : Education_Level  -> Graduate=0, Not Graduate=1
# OneHot(drop first) baselines     -> Employment_Status=Business, Marital_Status=Married,
#                                     Loan_Purpose=Business, Property_Area=Rural,
#                                     Gender=Female, Employer_Category=Business
OPTIONS = {
    "Employment_Status": ["Business", "Salaried", "Self-employed", "Unemployed"],
    "Marital_Status": ["Married", "Single"],
    "Loan_Purpose": ["Business", "Car", "Education", "Home", "Personal"],
    "Property_Area": ["Rural", "Semiurban", "Urban"],
    "Gender": ["Female", "Male"],
    "Employer_Category": ["Business", "Government", "MNC", "Private", "Unemployed"],
}
NUMERIC = ["Applicant_Income", "Coapplicant_Income", "Age", "Dependents", "Existing_Loans",
           "Savings", "Collateral_Value", "Loan_Amount", "Loan_Term", "Credit_Score", "DTI_Ratio"]


def preprocess(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw applicant columns -> exact feature matrix used in training."""
    df = raw.copy()
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df[c] = df[c].fillna(df[c].median())

    out = pd.DataFrame(index=df.index)
    for c in ["Applicant_Income", "Coapplicant_Income", "Age", "Dependents", "Existing_Loans",
              "Savings", "Collateral_Value", "Loan_Amount", "Loan_Term"]:
        out[c] = df[c]
    out["Education_Level"] = (df["Education_Level"].astype(str).str.strip().str.lower()
                              .eq("not graduate").astype(int))
    for col, cats in OPTIONS.items():
        for cat in cats[1:]:  # first category is the dropped baseline
            out[f"{col}_{cat}"] = (df[col].astype(str).str.strip().str.lower() == cat.lower()).astype(float)
    out["DTI_Ratio_sq"] = df["DTI_Ratio"] ** 2
    out["Credit_Score_sq"] = df["Credit_Score"] ** 2
    return out.reindex(columns=feature_names, fill_value=0)


def risk_label(p):
    if p >= 0.70:
        return "Low", "🟢"
    if p >= 0.40:
        return "Medium", "🟠"
    return "High", "🔴"


st.title("🏦 CreditWise Loan Approval Predictor")
st.write("Applicant ki basic details daalein aur instantly loan approval prediction paayein.")

tab1, tab2, tab3 = st.tabs(["🧍 Single Applicant", "📂 Batch (CSV)", "📊 Model Info"])

# ------------------------------------------------------------------ single ---
with tab1:
    st.subheader("Enter Applicant Details")
    c1, c2 = st.columns(2)
    with c1:
        age = st.slider("Age", 21, 59, 35)
        gender = st.selectbox("Gender", OPTIONS["Gender"], index=1)
        marital = st.selectbox("Marital Status", OPTIONS["Marital_Status"])
        dependents = st.slider("Dependents", 0, 3, 1)
        education = st.selectbox("Education Level", ["Graduate", "Not Graduate"])
        employment = st.selectbox("Employment Status", OPTIONS["Employment_Status"], index=1)
        employer = st.selectbox("Employer Category", OPTIONS["Employer_Category"], index=3)
        app_income = st.number_input("Applicant Monthly Income", 0, 1_000_000, 10000, step=500)
        coapp_income = st.number_input("Co-applicant Monthly Income", 0, 1_000_000, 5000, step=500)
    with c2:
        credit_score = st.slider("Credit Score", 300, 900, 680)
        dti = st.slider("DTI Ratio (Debt-to-Income)", 0.05, 1.0, 0.35, step=0.01)
        existing_loans = st.slider("Existing Loans", 0, 4, 1)
        savings = st.number_input("Savings Balance", 0, 10_000_000, 10000, step=500)
        collateral = st.number_input("Collateral Value", 0, 10_000_000, 25000, step=1000)
        loan_amount = st.number_input("Loan Amount Requested", 0, 10_000_000, 20000, step=1000)
        loan_term = st.select_slider("Loan Term (months)", options=[12, 24, 36, 48, 60, 72, 84], value=48)
        purpose = st.selectbox("Loan Purpose", OPTIONS["Loan_Purpose"], index=3)
        area = st.selectbox("Property Area", OPTIONS["Property_Area"], index=2)

    if st.button("🔮 Predict Loan Approval", type="primary"):
        raw = pd.DataFrame([{
            "Applicant_Income": app_income, "Coapplicant_Income": coapp_income, "Age": age,
            "Dependents": dependents, "Existing_Loans": existing_loans, "Savings": savings,
            "Collateral_Value": collateral, "Loan_Amount": loan_amount, "Loan_Term": loan_term,
            "Credit_Score": credit_score, "DTI_Ratio": dti, "Education_Level": education,
            "Employment_Status": employment, "Marital_Status": marital, "Loan_Purpose": purpose,
            "Property_Area": area, "Gender": gender, "Employer_Category": employer,
        }])
        X = preprocess(raw)
        pred = int(model.predict(X)[0])
        p_app = float(model.predict_proba(X)[0][1])
        risk, icon = risk_label(p_app)

        st.header("Prediction Result")
        r1, r2 = st.columns([1, 1])
        with r1:
            if pred == 1:
                st.success("✅ Loan Likely APPROVED")
            else:
                st.error("⚠️ Loan Likely REJECTED")
            st.metric("Approval Probability", f"{p_app:.2f}")
            st.write(f"Risk Level: {icon} **{risk}**")
        with r2:
            st.write("**Probability Gauge:**")
            st.progress(p_app)
            st.caption("0 = Rejection sure | 1 = Approval sure")

        with st.expander("Show Prediction Details"):
            st.write("Model-ready features:")
            st.dataframe(X.T.rename(columns={0: "Value"}))

        report = raw.copy()
        report["Prediction"] = "Approved" if pred == 1 else "Rejected"
        report["Approval_Probability"] = round(p_app, 4)
        report["Generated_At"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        st.download_button("📥 Download Prediction Report",
                           report.to_csv(index=False).encode("utf-8"),
                           "loan_prediction_report.csv", "text/csv")

# ------------------------------------------------------------------- batch ---
with tab2:
    st.subheader("Upload CSV for bulk predictions")
    st.caption("CSV mein original dataset jaise raw columns hone chahiye (loan_approval_data.csv format). "
               "`Applicant_ID` aur `Loan_Approved` optional hain.")
    required = NUMERIC + ["Education_Level"] + list(OPTIONS)
    up = st.file_uploader("Upload CSV file", type=["csv"])
    if up is not None:
        data = pd.read_csv(up)
        st.dataframe(data.head())
        missing = [c for c in required if c not in data.columns]
        if missing:
            st.error(f"Missing required columns: {missing}")
        else:
            X = preprocess(data)
            result = data.copy()
            result["Prediction"] = pd.Series(model.predict(X), index=data.index).map({1: "Approved", 0: "Rejected"})
            result["Approval_Probability"] = model.predict_proba(X)[:, 1].round(4)
            st.subheader("Prediction Results")
            st.dataframe(result)
            st.download_button("📥 Download Predictions CSV",
                               result.to_csv(index=False).encode("utf-8"),
                               "predictions.csv", "text/csv")
            st.subheader("Prediction Summary")
            st.bar_chart(result["Prediction"].value_counts())

# ------------------------------------------------------------------- info ---
with tab3:
    st.subheader("Best Model: Gradient Boosting")
    st.write("9 models compare kiye gaye; F1 score ke basis par Gradient Boosting best raha.")
    comp = pd.DataFrame({
        "Model": ["Gradient Boosting", "Random Forest", "Decision Tree", "AdaBoost", "MLP Neural Network",
                  "SVM", "Logistic Regression", "Gaussian Naive Bayes", "KNN"],
        "Accuracy": [0.910, 0.905, 0.895, 0.885, 0.825, 0.815, 0.815, 0.800, 0.745],
        "F1 Score": [0.9123, 0.9070, 0.8952, 0.8875, 0.8282, 0.8213, 0.8190, 0.8009, 0.7444],
    })
    st.dataframe(comp, hide_index=True)
    st.caption("Test set: 200 samples | Rejected recall 0.89, Approved recall 0.97")
