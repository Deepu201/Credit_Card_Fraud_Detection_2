# ==========================
# Credit Card Fraud Detection App
# ==========================
import streamlit as st
import pandas as pd
import joblib

# --------------------
# Load saved model
# --------------------
model = joblib.load("fraud_model.pkl")

# --------------------
# Page Config
# --------------------
st.set_page_config(page_title="Credit Card Fraud Detection", layout="centered")
st.title("💳 Credit Card Fraud Detection")
st.write("Enter transaction details (Time, V1–V28, Amount) to check for fraud.")

# --------------------
# User Input Form
# --------------------
def user_input():
    data = {}
    data["Time"] = st.number_input("Time (seconds)", value=0.0, format="%.2f")
    for i in range(1,29):
        data[f"V{i}"] = st.number_input(f"V{i}", value=0.0, format="%.5f")
    data["Amount"] = st.number_input("Transaction Amount", value=0.0, format="%.2f")
    return pd.DataFrame([data])

input_df = user_input()

# --------------------
# Single Prediction
# --------------------
if st.button("🔍 Predict Fraud"):
    try:
        pred = model.predict(input_df)[0]
        prob = model.predict_proba(input_df)[0][1]

        if pred == 1:
            st.error(f"⚠️ Fraudulent Transaction! Probability: {prob:.2f}")
        else:
            st.success(f"✅ Legitimate Transaction. Probability: {prob:.2f}")
    except Exception as e:
        st.error(f"Error: {e}")

# --------------------
# Batch CSV Upload
# --------------------
st.subheader("Upload CSV for Batch Prediction")
uploaded_file = st.file_uploader("Choose CSV", type="csv")

if uploaded_file is not None:
    try:
        df_csv = pd.read_csv(uploaded_file)
        required_cols = model.get_booster().feature_names

        # Fill missing columns with default 0
        for col in required_cols:
            if col not in df_csv.columns:
                df_csv[col] = 0.0

        # Keep only required columns
        df_csv_pred = df_csv[required_cols]

        # Predictions
        df_csv["Prediction"] = model.predict(df_csv_pred)
        df_csv["Fraud_Probability"] = model.predict_proba(df_csv_pred)[:,1]

        st.write(df_csv)
        df_csv.to_csv("predicted_transactions.csv", index=False)
        st.success("✅ Predictions saved to predicted_transactions.csv")
    except Exception as e:
        st.error(f"Error processing CSV: {e}")
