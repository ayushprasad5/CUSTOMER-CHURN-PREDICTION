"""
Streamlit app — Customer Churn Prediction Dashboard.

Run with: streamlit run app/app.py
"""
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import json
import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_prep import engineer_features

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="wide")

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")


@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(MODELS_DIR, "best_model.pkl"))
    with open(os.path.join(MODELS_DIR, "metadata.json")) as f:
        metadata = json.load(f)

    # Build the SHAP explainer fresh (rather than unpickling one) — this avoids
    # cross-machine/cross-Python-version pickle issues with SHAP's internal
    # numba-compiled objects, at the cost of a couple extra seconds on first load.
    preprocessor = model.named_steps["prep"]
    clf = model.named_steps["clf"]
    X_train = pd.read_csv(os.path.join(MODELS_DIR, "X_train.csv"))
    X_train_transformed = preprocessor.transform(X_train)
    if hasattr(X_train_transformed, "toarray"):
        X_train_transformed = X_train_transformed.toarray()

    model_type = type(clf).__name__
    if model_type in ("RandomForestClassifier", "XGBClassifier", "LGBMClassifier"):
        explainer = shap.TreeExplainer(clf)
    else:
        background = shap.sample(X_train_transformed, 100, random_state=42)
        explainer = shap.LinearExplainer(clf, background)

    num_features = preprocessor.transformers_[0][2]
    cat_encoder = preprocessor.transformers_[1][1]
    cat_features = preprocessor.transformers_[1][2]
    feature_names = list(num_features) + list(cat_encoder.get_feature_names_out(cat_features))

    return model, metadata, explainer, feature_names


model, metadata, explainer, feature_names = load_artifacts()
threshold = metadata["cost_optimized_threshold"]

st.title("📉 Customer Churn Prediction")
st.caption(
    f"Best model: **{metadata['best_model_name']}** · "
    f"ROC-AUC: **{metadata['results'][metadata['best_model_name']]['roc_auc']:.3f}** · "
    f"Decision threshold (cost-optimized): **{threshold:.2f}**"
)

tab1, tab2, tab3 = st.tabs(["🔮 Predict", "📊 Model Insights", "📁 Batch Scoring"])

# ---------------------------------------------------------------------------
# TAB 1 — Single customer prediction
# ---------------------------------------------------------------------------
with tab1:
    st.subheader("Score a single customer")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Demographics**")
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", ["No", "Yes"])
        partner = st.selectbox("Has Partner", ["No", "Yes"])
        dependents = st.selectbox("Has Dependents", ["No", "Yes"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)

    with col2:
        st.markdown("**Services**")
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_sec = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        device_protect = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

    with col3:
        st.markdown("**Account & Billing**")
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )
        monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 200.0, 70.0, step=1.0)
        total_charges = st.number_input(
            "Total Charges ($)", 0.0, 10000.0, float(monthly_charges * max(tenure, 1)), step=10.0
        )

    if st.button("Predict Churn Risk", type="primary"):
        raw = pd.DataFrame([{
            "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
            "tenure": tenure, "PhoneService": phone, "MultipleLines": multiple_lines,
            "InternetService": internet, "OnlineSecurity": online_sec, "OnlineBackup": online_backup,
            "DeviceProtection": device_protect, "TechSupport": tech_support, "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies, "Contract": contract, "PaperlessBilling": paperless,
            "PaymentMethod": payment, "MonthlyCharges": monthly_charges, "TotalCharges": total_charges,
        }])
        featured = engineer_features(raw)

        proba = model.predict_proba(featured)[:, 1][0]
        pred = int(proba >= threshold)

        st.divider()
        c1, c2, c3 = st.columns(3)
        c1.metric("Churn Probability", f"{proba*100:.1f}%")
        c2.metric("Prediction", "⚠️ Likely to Churn" if pred else "✅ Likely to Stay")
        risk_tier = "High" if proba >= 0.6 else "Medium" if proba >= 0.3 else "Low"
        c3.metric("Risk Tier", risk_tier)

        # Local SHAP explanation
        preprocessor = model.named_steps["prep"]
        clf = model.named_steps["clf"]
        X_transformed = preprocessor.transform(featured)
        if hasattr(X_transformed, "toarray"):
            X_transformed = X_transformed.toarray()
        shap_vals = explainer.shap_values(X_transformed)

        contrib = pd.DataFrame({
            "feature": feature_names, "shap_value": shap_vals[0]
        }).sort_values("shap_value", key=abs, ascending=False).head(8)

        st.markdown("**Why this prediction?** (top contributing factors)")
        fig, ax = plt.subplots(figsize=(7, 4))
        colors = ["#EF4444" if v > 0 else "#3B82F6" for v in contrib["shap_value"]]
        ax.barh(contrib["feature"][::-1], contrib["shap_value"][::-1], color=colors[::-1])
        ax.set_xlabel("Impact on churn probability (red = increases risk, blue = decreases)")
        fig.tight_layout()
        st.pyplot(fig)

        if risk_tier == "High":
            st.warning(
                "**Suggested action:** Priority outreach with a retention offer — "
                "this customer profile matches the highest-risk segment."
            )
        elif risk_tier == "Medium":
            st.info("**Suggested action:** Add to a monitoring list / proactive check-in campaign.")
        else:
            st.success("**Suggested action:** No intervention needed — low churn risk.")

# ---------------------------------------------------------------------------
# TAB 2 — Model insights (precomputed charts)
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("Global model performance & churn drivers")

    colA, colB = st.columns(2)
    with colA:
        st.image(os.path.join(OUT_DIR, "08_roc_comparison.png"), caption="ROC Curve Comparison")
        st.image(os.path.join(OUT_DIR, "10_confusion_matrices.png"), caption="Confusion Matrices")
    with colB:
        st.image(os.path.join(OUT_DIR, "12_shap_top_features.png"), caption="Top Churn Drivers (SHAP)")
        st.image(os.path.join(OUT_DIR, "09_cost_threshold.png"), caption="Cost-Optimized Threshold")

    st.subheader("Exploratory data findings")
    colC, colD = st.columns(2)
    with colC:
        st.image(os.path.join(OUT_DIR, "02_churn_by_contract.png"))
        st.image(os.path.join(OUT_DIR, "05_churn_by_payment_internet.png"))
    with colD:
        st.image(os.path.join(OUT_DIR, "03_churn_by_tenure.png"))
        st.image(os.path.join(OUT_DIR, "07_high_risk_combo.png"))

    st.subheader("Risk tier breakdown (test set)")
    tier_df = pd.read_csv(os.path.join(OUT_DIR, "risk_tier_summary.csv"))
    st.dataframe(tier_df, use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 3 — Batch scoring
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("Score a batch of customers from CSV")
    st.caption(
        "Upload a CSV with the same raw columns as the Telco dataset "
        "(gender, SeniorCitizen, Partner, ... , MonthlyCharges, TotalCharges). "
        "customerID and Churn columns are optional and will be ignored/dropped."
    )
    uploaded = st.file_uploader("Upload CSV", type="csv")
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        ids = batch_df["customerID"] if "customerID" in batch_df.columns else pd.Series(range(len(batch_df)))
        drop_cols = [c for c in ["customerID", "Churn"] if c in batch_df.columns]
        batch_clean = batch_df.drop(columns=drop_cols)
        batch_clean["SeniorCitizen"] = batch_clean["SeniorCitizen"].map(
            {0: "No", 1: "Yes"}
        ) if batch_clean["SeniorCitizen"].dtype != object else batch_clean["SeniorCitizen"]
        batch_clean["TotalCharges"] = pd.to_numeric(batch_clean["TotalCharges"], errors="coerce").fillna(
            batch_clean["MonthlyCharges"] * batch_clean["tenure"]
        )
        batch_featured = engineer_features(batch_clean)

        proba = model.predict_proba(batch_featured)[:, 1]
        result = pd.DataFrame({
            "customerID": ids,
            "churn_probability": proba,
            "prediction": np.where(proba >= threshold, "Churn", "Stay"),
            "risk_tier": pd.cut(proba, [0, 0.3, 0.6, 1.0], labels=["Low", "Medium", "High"]),
        })
        st.dataframe(result.sort_values("churn_probability", ascending=False), use_container_width=True)
        st.download_button(
            "Download predictions as CSV",
            result.to_csv(index=False).encode(),
            file_name="churn_predictions.csv",
            mime="text/csv",
        )

st.divider()
st.caption(
    "Built by Ayush Prasad · Telco Customer Churn dataset (IBM sample data) · "
    "Models: Logistic Regression, Random Forest, XGBoost · SMOTE for class imbalance · SHAP for explainability"
)
