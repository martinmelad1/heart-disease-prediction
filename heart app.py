import sys
import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Show Python environment info (for debugging)
st.write(f"Using Python: {sys.executable}")
st.write(f"Python version: {sys.version}")

# Load trained pipeline
pipeline = joblib.load('best_heart_disease_pipeline.pkl')

st.title("❤️ Heart Disease Prediction App")

st.sidebar.header("Patient Data Input")

# === Numeric inputs ===
age = st.sidebar.number_input("Age", min_value=1, max_value=120, value=50)
trestbps = st.sidebar.number_input("Resting Blood Pressure", min_value=80, max_value=200, value=120)
chol = st.sidebar.number_input("Cholesterol", min_value=100, max_value=600, value=200)
thalach = st.sidebar.number_input("Max Heart Rate Achieved", min_value=60, max_value=220, value=150)
oldpeak = st.sidebar.number_input("ST Depression (oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
ca = st.sidebar.number_input("Number of Major Vessels (0-3)", min_value=0, max_value=3, value=0)

# === Categorical inputs ===
sex = st.sidebar.selectbox("Sex", options=[0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
cp = st.sidebar.selectbox("Chest Pain Type", options=[1, 2, 3, 4])
fbs = st.sidebar.selectbox("Fasting Blood Sugar > 120 mg/dl", options=[0, 1])
restecg = st.sidebar.selectbox("Resting ECG Results", options=[0, 1, 2])
exang = st.sidebar.selectbox("Exercise Induced Angina", options=[0, 1])
slope = st.sidebar.selectbox("Slope of ST Segment", options=[1, 2, 3])
thal = st.sidebar.selectbox("Thalassemia", options=[3, 6, 7])

# Create DataFrame for model input
input_df = pd.DataFrame({
    'age': [age],
    'trestbps': [trestbps],
    'chol': [chol],
    'thalach': [thalach],
    'oldpeak': [oldpeak],
    'ca': [ca],
    'sex': [sex],
    'cp': [cp],
    'fbs': [fbs],
    'restecg': [restecg],
    'exang': [exang],
    'slope': [slope],
    'thal': [thal]
})

# Prediction
if st.button("🔍 Predict Heart Disease Risk"):
    # Match training columns
    input_processed = pd.get_dummies(input_df)
    input_processed = input_processed.reindex(columns=pipeline.feature_names_in_, fill_value=0)

    pred = pipeline.predict(input_processed)
    proba = pipeline.predict_proba(input_processed)

    st.subheader("Prediction Result")
    st.write("✅ No Heart Disease" if pred[0] == 0 else "⚠️ Has Heart Disease")

    st.subheader("Prediction Probabilities")
    for i, prob in enumerate(proba[0]):
        st.write(f"Class {i}: {prob:.4f}")
