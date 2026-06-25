# ====================================================================
# FILE NAME: app.py (LIGHT-WEIGHT & SUPER FAST FRONTEND)
# ====================================================================
import streamlit as st
import pandas as pd
import numpy as np
import pickle

st.set_page_config(page_title="Credit Card Fraud Detector", page_icon="🛡️", layout="wide")

# Dark Theme Dashboard Styling
st.markdown("""
    <style>
    .main { background-color: #0f172a; color: #f8fafc; }
    .stButton>button { background-color: #22c55e; color: white; font-weight: bold; width: 100%; border-radius: 8px; }
    .stButton>button:hover { background-color: #16a34a; }
    h1 { color: #22c55e; }
    </style>
    """, unsafe_allow_html=True)

st.title("🛡️ AI-Powered Credit Card Fraud Detection System")
st.write("Input transaction details below to evaluate risk in real-time.")

# Load model and scaler safely
try:
    with open('fraud_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    model_loaded = True
except FileNotFoundError:
    model_loaded = False

# Layout columns for inputs
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("💳 Transaction Bounds")
    time_input = st.number_input("Transaction Time (Seconds)", min_value=0, value=100)
    amount_input = st.number_input("Transaction Amount ($)", min_value=0.0, value=50.0)

with col2:
    st.subheader("🧬 Latent Features (V1 - V5)")
    v1 = st.slider("Feature V1", -30.0, 30.0, 0.0)
    v2 = st.slider("Feature V2", -30.0, 30.0, 0.0)
    v3 = st.slider("Feature V3", -30.0, 30.0, 0.0)
    v4 = st.slider("Feature V4", -30.0, 30.0, 0.0)
    v5 = st.slider("Feature V5", -30.0, 30.0, 0.0)

st.divider()

if st.button("🔍 Run Fraud Risk Analysis"):
    if model_loaded:
        # Preprocessing inputs
        scaled_amount = scaler.transform([[amount_input]])[0][0]
        scaled_time = scaler.transform([[time_input]])[0][0]
        dummy_v_features = [0.0] * 23
        full_features = [v1, v2, v3, v4, v5] + dummy_v_features + [scaled_amount, scaled_time]
        input_data = np.array(full_features).reshape(1, -1)
        
        # Predict
        prediction = model.predict(input_data)
        probability = model.predict_proba(input_data)[0][1]
        
        st.subheader("📊 Analysis Verdict")
        if prediction[0] == 1:
            st.error(f"🚨 FRAUDULENT TRANSACTION DETECTED! (Risk Probability: {probability*100:.2f}%)")
        else:
            st.success(f"✅ TRANSACTION SECURE: Normal Activity. (Risk Probability: {probability*100:.2f}%)")
        st.metric(label="Calculated Risk Score", value=f"{probability*100:.4f} %")
    else:
        st.error("Please execute 'model.py' first to generate model binaries.")