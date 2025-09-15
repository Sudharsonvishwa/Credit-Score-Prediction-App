import streamlit as st
import pandas as pd
import pickle

# --- Load the Saved Model and Scaler ---/
# 'rb' means 'read binary'
with open(r'model.pkl', 'rb') as model_file:
    model = pickle.load(model_file)

with open('scaler.pkl', 'rb') as scaler_file:
    scaler = pickle.load(scaler_file)

# --- Streamlit Web App Interface ---
st.title("Credit Score Prediction Web App 🏦")
st.write("Enter customer details to predict if they have a high credit score.")

# --- User Input Fields ---
# Create input fields in two columns for a cleaner look
col1, col2 = st.columns(2)

with col1:
    customer_age = st.number_input("Customer Age", min_value=18, max_value=100, value=40)
    monthly_income = st.number_input("Monthly Income ($)", min_value=0, value=50000)
    loan_amount = st.number_input("Loan Amount ($)", min_value=0, value=100000)

with col2:
    years_with_bank = st.number_input("Years with Bank", min_value=0, max_value=50, value=5)
    savings = st.number_input("Savings ($)", min_value=0, value=20000)

# --- Prediction Logic ---
if st.button("Predict Credit Score"):
    # Create a DataFrame from the user's input
    input_data = pd.DataFrame({
        'Customer_Age': [customer_age],
        'Monthly_Income': [monthly_income],
        'Loan_Amount': [loan_amount],
        'Years_with_Bank': [years_with_bank],
        'Savings': [savings]
    })

    # Scale the input data using the loaded scaler
    input_data_scaled = scaler.transform(input_data)

    # Make a prediction
    prediction = model.predict(input_data_scaled)
    prediction_proba = model.predict_proba(input_data_scaled)

    # --- Display the Result ---
    st.subheader("Prediction Result")
    if prediction[0] == 1:
        st.success("This customer is likely to have a **High Credit Score** 👍")
    else:
        st.error("This customer is likely to have a **Low Credit Score** 👎")

    st.write("Prediction Probability:")
    st.write(f"Probability of Low Credit Score: {prediction_proba[0][0]:.2f}")
    st.write(f"Probability of High Credit Score: {prediction_proba[0][1]:.2f}")