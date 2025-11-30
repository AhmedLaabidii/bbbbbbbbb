"""
Mario Hack – Stroke Prediction System
Streamlit app for clinical risk prediction
"""

import streamlit as st
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
import joblib
import numpy as np
import pandas as pd
from utils import load_model, explain_shap

MODEL_PATH = 'hackathon/model_bundle.joblib'  # Latest trained model bundle (dict)

st.set_page_config(page_title="Mario Hack – Stroke Prediction", layout="centered")
st.title("Mario Hack – Intelligent Stroke Prediction System")
st.markdown("#### Clinical Input Form\nFill in the patient details below. All fields are required for accurate prediction.")


def get_patient_input():
    # Quick form for user input
    gender      = st.selectbox("Gender", ["Male", "Female", "Other"])
    age         = st.number_input("Age", min_value=0, max_value=120, value=50)
    hypertension= st.selectbox("Hypertension", [0, 1], format_func=lambda x: "Yes" if x else "No")
    heart_disease= st.selectbox("Heart Disease", [0, 1], format_func=lambda x: "Yes" if x else "No")
    ever_married= st.selectbox("Marital Status", ["Yes", "No"])
    work_type   = st.selectbox("Work Type", ["Private", "Self-employed", "Govt_job", "children", "Never_worked"])
    residence   = st.selectbox("Residence Type", ["Urban", "Rural"])
    glucose     = st.number_input("Average Glucose Level", min_value=0.0, max_value=300.0, value=100.0)
    bmi         = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0)
    smoking     = st.selectbox("Smoking Status", ["never smoked", "formerly smoked", "smokes", "Unknown"])
    return {
        "gender": gender,
        "age": age,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "ever_married": ever_married,
        "work_type": work_type,
        "Residence_type": residence,
        "avg_glucose_level": glucose,
        "bmi": bmi,
        "smoking_status": smoking
    }

# Helper to fill missing values (used below)
def fill_missing_values(data):
    for k, v in data.items():
        # quick fix for edge-case: treat empty string and None
        if v == "" or v is None:
            data[k] = np.nan if k in ["age", "avg_glucose_level", "bmi"] else "Unknown"
    return data

def bmi_category(bmi):
    if bmi < 18.5:
        return 'underweight'
    elif bmi < 25:
        return 'normal'
    elif bmi < 30:
        return 'overweight'
    else:
        return 'obese'


try:
    # Load the trained pipeline for predictions (see train.py)
    model = load_model(MODEL_PATH)
except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()

user_input = get_patient_input()
user_input = fill_missing_values(user_input)
input_df = pd.DataFrame([user_input])

if st.button("Predict Stroke Risk"):
    # Use helper to fill missing values
    user_input = fill_missing_values(user_input)
    input_df = pd.DataFrame([user_input])

    # Load expected feature names from model_bundle.joblib
    try:
        bundle = load_model(MODEL_PATH)
        expected_cols = bundle["feature_names"]
        preprocessor = bundle["preprocessor"]
        model = bundle["model"]
    except Exception as e:
        st.error(f"Could not load model bundle: {e}")
        st.stop()
    # Add missing columns and reorder
    for col in expected_cols:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[expected_cols]
    # Convert categorical columns to category dtype if present
    cat_cols = [c for c in input_df.columns if input_df[c].dtype == object]
    for col in cat_cols:
        input_df[col] = input_df[col].astype("category")
    try:
        X_trans = preprocessor.transform(input_df)
        prob = model.predict_proba(X_trans)[0, 1]
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.stop()

    risk_pct = int(round(prob * 100))
    st.markdown(f"## Stroke Risk: **{risk_pct}%**")
    st.progress(risk_pct)

    # Color badge (could be a function, but not worth it here)
    if risk_pct < 20:
        st.success("Low Risk")
        badge_color = "green"
    elif risk_pct < 50:
        st.warning("Moderate Risk")
        badge_color = "orange"
    else:
        st.error("High Risk")
        badge_color = "red"

    st.markdown(f'<span style="color:{badge_color};font-size:24px;font-weight:bold;">Risk Level: {risk_pct}%</span>', unsafe_allow_html=True)

    # SHAP feature importance
    st.markdown("### Key Aggravating Factors")
    try:
        import shap
        # Convert to dense if sparse
        if hasattr(X_trans, 'toarray'):
            X_dense = X_trans.toarray()
        else:
            X_dense = np.array(X_trans)
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_dense)
        top_idx = np.argsort(-np.abs(shap_vals[0]))[:3]
        feature_names = bundle["feature_names"]
        for idx in top_idx:
            st.write(f"- {feature_names[idx]}")
    except Exception as e:
        st.write("(Could not compute SHAP factors)")  # quick fallback for edge-case

    st.caption("Prediction time < 1s. App loads < 2s.")