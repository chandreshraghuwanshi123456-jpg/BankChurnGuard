import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import os

st.set_page_config(page_title="Bank Churn Predictor", layout="centered")

st.title("Bank Customer Churn Predictor")
st.write("Enter customer details to predict the probability of churn.")

# --- Load Artifacts ---
@st.cache_resource
def load_artifacts():
    # 1. Load Model
    if not os.path.exists("model.h5"):
        st.error("Error: 'model.h5' not found. Please ensure you ran the fixes.py script.")
        return None, None, None
    model = tf.keras.models.load_model("model.h5")
    
    # 2. Load Scaler
    if not os.path.exists("scaler.pkl"):
        st.error("Error: 'scaler.pkl' not found.")
        return None, None, None
    scaler = joblib.load("scaler.pkl")
    
    # 3. Load Feature Columns
    if not os.path.exists("features.pkl"):
        st.error("Error: 'features.pkl' not found.")
        return None, None, None
    features = joblib.load("features.pkl")
    
    return model, scaler, features

model, scaler, feature_names = load_artifacts()

if model is not None:
    # --- Input Form ---
    with st.form("prediction_form"):
        st.subheader("Customer Data")
        
        col1, col2 = st.columns(2)
        
        with col1:
            credit_score = st.number_input("Credit Score", 300, 1000, 650)
            geography = st.selectbox("Geography", ["France", "Spain", "Germany"])
            gender = st.selectbox("Gender", ["Male", "Female"])
            age = st.number_input("Age", 18, 100, 40)
            tenure = st.number_input("Tenure (Years)", 0, 10, 3)
            
        with col2:
            balance = st.number_input("Balance", 0.0, 250000.0, 60000.0)
            num_products = st.selectbox("Num of Products", [1, 2, 3, 4])
            has_cr_card = st.selectbox("Has Credit Card?", ["Yes", "No"])
            is_active = st.selectbox("Is Active Member?", ["Yes", "No"])
            salary = st.number_input("Estimated Salary", 0.0, 200000.0, 50000.0)

        submitted = st.form_submit_button("Predict Churn")

    if submitted:
        # 1. Create Raw DataFrame
        input_data = pd.DataFrame({
            'CreditScore': [credit_score],
            'Geography': [geography],
            'Gender': [gender],
            'Age': [age],
            'Tenure': [tenure],
            'Balance': [balance],
            'NumOfProducts': [num_products],
            'HasCrCard': [1 if has_cr_card == "Yes" else 0],
            'IsActiveMember': [1 if is_active == "Yes" else 0],
            'EstimatedSalary': [salary]
        })

        # 2. Preprocessing (One-Hot Encoding)
        input_data = pd.get_dummies(input_data, columns=['Geography', 'Gender'], drop_first=True)

        # 3. Align Columns with Training Data
        for col in feature_names:
            if col not in input_data.columns:
                input_data[col] = 0
        
        # Reorder columns to match training exactly
        input_data = input_data[feature_names]

        # 4. Scale
        input_scaled = scaler.transform(input_data)

        # 5. Predict
        try:
            prediction_prob = model.predict(input_scaled, verbose=0)[0][0]
            prediction_class = "Churn" if prediction_prob > 0.5 else "No Churn"
            
            st.markdown("---")
            col_res1, col_res2 = st.columns(2)
            
            with col_res1:
                st.metric("Prediction", prediction_class)
            
            with col_res2:
                st.metric("Probability", f"{prediction_prob:.2%}")
                
            if prediction_prob > 0.5:
                st.error("This customer is likely to leave the bank.")
            else:
                st.success("This customer is likely to stay.")
                
        except Exception as e:
            st.error(f"Error during prediction: {e}")