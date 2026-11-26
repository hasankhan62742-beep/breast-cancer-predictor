import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

st.set_page_config(page_title="Breast Cancer Diagnosis Predictor", page_icon="🎗️", layout="wide")

@st.cache_resource
def load_artifacts():
    model = joblib.load("breast_cancer_model.pkl")
    feature_names = joblib.load("feature_names.pkl")
    # NOTE: shap_explainer.pkl is not loaded on purpose - it was pickled with numba
    # inside it (Python 3.12 training env) and Streamlit Cloud cannot unpickle it.
    # Building the explainer fresh from the model gives the same SHAP output.
    explainer = shap.TreeExplainer(model)
    return model, feature_names, explainer

model, feature_names, explainer = load_artifacts()

st.title("🎗️ Breast Cancer Diagnosis Predictor")
st.markdown(
    "AI-powered diagnostic support using **XGBoost** with **SHAP explainability**. "
    "Enter tumor measurements below to get a prediction with transparent reasoning."
)
st.divider()

# Sidebar inputs - grouped by mean/error/worst
st.sidebar.header("📋 Patient Tumor Measurements")
input_vals = {}

groups = {
    "Mean Values": [f for f in feature_names if f.startswith("mean")],
    "Error Values": [f for f in feature_names if "error" in f],
    "Worst Values": [f for f in feature_names if f.startswith("worst")],
}

for group_name, feats in groups.items():
    with st.sidebar.expander(group_name, expanded=(group_name == "Mean Values")):
        for feat in feats:
            input_vals[feat] = st.number_input(feat, value=0.0, format="%.4f", key=feat)

predict_btn = st.sidebar.button("🔍 Predict Diagnosis", use_container_width=True, type="primary")

if predict_btn:
    input_df = pd.DataFrame([input_vals])[feature_names]

    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0]

    col1, col2 = st.columns([1, 1.5])

    with col1:
        st.subheader("Prediction")
        if pred == 0:
            st.error("⚠️ **Malignant** (Cancerous)")
        else:
            st.success("✅ **Benign** (Non-cancerous)")

        st.metric("Confidence", f"{max(prob)*100:.1f}%")
        st.write(f"Malignant probability: {prob[0]*100:.1f}%")
        st.write(f"Benign probability: {prob[1]*100:.1f}%")

        st.info(
            "ℹ️ This is an AI decision-support tool, not a medical diagnosis. "
            "Always consult a qualified oncologist."
        )

    with col2:
        st.subheader("Why this prediction? (SHAP Explanation)")
        shap_values = explainer.shap_values(input_df)

        fig, ax = plt.subplots(figsize=(8, 6))
        shap.plots.waterfall(
            shap.Explanation(
                values=shap_values[0],
                base_values=explainer.expected_value,
                data=input_df.iloc[0],
                feature_names=feature_names
            ),
            show=False
        )
        st.pyplot(fig)

st.divider()
st.caption("Built with XGBoost + SHAP + Streamlit | Qadeer Automations")
