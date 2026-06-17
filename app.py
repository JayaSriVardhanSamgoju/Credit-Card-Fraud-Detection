import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="wide")

@st.cache_resource
def load_model():
    with open('saved_model/model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('saved_model/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler

# Load model
try:
    model, scaler = load_model()
except FileNotFoundError:
    st.error("Model or Scaler not found. Please train the model first by running `python fraud_detection_model.py`.")
    st.stop()

st.title("💳 Credit Card Fraud Detection System")
st.markdown("""
This application uses a Machine Learning model to detect fraudulent credit card transactions. 
Enter the transaction details below to check if it's **Legitimate** or **Fraudulent**.
""")

st.sidebar.header("Sample Transactions")
st.sidebar.info("Use these buttons to quickly fill the form with sample data.")

# We provide some sample data for quick testing
sample_legit = {
    'Time': 0.0, 'V1': -1.359807, 'V2': -0.072781, 'V3': 2.536347, 'V4': 1.378155, 'V5': -0.338321, 
    'V6': 0.462388, 'V7': 0.239599, 'V8': 0.098698, 'V9': 0.363787, 'V10': 0.090794, 'V11': -0.551600, 
    'V12': -0.617801, 'V13': -0.991390, 'V14': -0.311169, 'V15': 1.468177, 'V16': -0.470401, 'V17': 0.207971, 
    'V18': 0.025791, 'V19': 0.403993, 'V20': 0.251412, 'V21': -0.018307, 'V22': 0.277838, 'V23': -0.110474, 
    'V24': 0.066928, 'V25': 0.128539, 'V26': -0.189115, 'V27': 0.133558, 'V28': -0.021053, 'Amount': 149.62
}

sample_fraud = {
    'Time': 406.0, 'V1': -2.312227, 'V2': 1.951992, 'V3': -1.609851, 'V4': 3.997906, 'V5': -0.522188, 
    'V6': -1.426545, 'V7': -2.537387, 'V8': 1.391657, 'V9': -2.770089, 'V10': -2.772272, 'V11': 3.202033, 
    'V12': -2.899907, 'V13': -0.595222, 'V14': -4.289254, 'V15': 0.389724, 'V16': -1.140747, 'V17': -2.830056, 
    'V18': -0.016822, 'V19': 0.416956, 'V20': 0.126911, 'V21': 0.517232, 'V22': -0.035049, 'V23': -0.465211, 
    'V24': 0.320198, 'V25': 0.044519, 'V26': 0.177840, 'V27': 0.261145, 'V28': -0.143276, 'Amount': 0.00
}

# Session state to hold input values
if 'input_data' not in st.session_state:
    st.session_state['input_data'] = {k: 0.0 for k in sample_legit.keys()}

if st.sidebar.button("Load Sample Legitimate Transaction"):
    st.session_state['input_data'] = sample_legit.copy()

if st.sidebar.button("Load Sample Fraudulent Transaction"):
    st.session_state['input_data'] = sample_fraud.copy()

st.write("### Transaction Details")
col1, col2, col3 = st.columns(3)

input_vals = {}
keys = list(sample_legit.keys())

# Let's group the inputs cleanly
with col1:
    input_vals['Time'] = st.number_input("Time (Seconds from first transaction)", value=st.session_state['input_data']['Time'], format="%.2f")
    input_vals['Amount'] = st.number_input("Transaction Amount ($)", value=st.session_state['input_data']['Amount'], format="%.2f")
    for i in range(1, 10):
        key = f'V{i}'
        input_vals[key] = st.number_input(key, value=st.session_state['input_data'][key], format="%.6f")

with col2:
    for i in range(10, 20):
        key = f'V{i}'
        input_vals[key] = st.number_input(key, value=st.session_state['input_data'][key], format="%.6f")

with col3:
    for i in range(20, 29):
        key = f'V{i}'
        input_vals[key] = st.number_input(key, value=st.session_state['input_data'][key], format="%.6f")

st.write("---")
if st.button("🔍 Predict Transaction Status", type="primary"):
    
    # Prepare data for prediction
    input_df = pd.DataFrame([input_vals])
    # Reorder columns to match training data exactly
    input_df = input_df[keys]
    
    # Scale Time and Amount
    input_df[['Time', 'Amount']] = scaler.transform(input_df[['Time', 'Amount']])
    
    # Predict
    prediction = model.predict(input_df)
    prob = model.predict_proba(input_df)[0][1]
    
    st.write("### Prediction Result")
    if prediction[0] == 1:
        st.error(f"🚨 **Fraudulent Transaction Detected!**")
        st.write(f"**Fraud Probability:** {prob:.2%}")
        st.progress(prob)
    else:
        st.success(f"✅ **Legitimate Transaction**")
        st.write(f"**Fraud Probability:** {prob:.2%}")
        st.progress(prob)
