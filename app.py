import streamlit as st
import pandas as pd
import joblib

# ---------------- Load model & scaler ----------------
model = joblib.load("insurance_model.pkl")
scaler = joblib.load("insurance_scaler.pkl")

USD_TO_INR = 83.0  # Conversion rate

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Insurance Charges Prediction System",
    layout="centered"
)

st.title("Insurance Charges Prediction System")
st.write("Predict medical insurance costs using a Machine Learning model")

st.divider()

# ---------------- User Inputs ----------------
st.subheader("Enter Customer Details")

age = st.number_input(
    "Age (18–100 years)",
    min_value=18,
    max_value=100,
    value=None,
    placeholder="Enter age"
)

sex = st.selectbox(
    "Gender",
    ["Female", "Male"]
)

bmi = st.number_input(
    "BMI (10–50)",
    min_value=10.0,
    max_value=50.0,
    value=None,
    format="%.2f",
    placeholder="e.g., 23.5"
)

children = st.number_input(
    "Number of Children (0–5)",
    min_value=0,
    max_value=5,
    value=None,
    placeholder="Enter number of children"
)

smoker = st.selectbox(
    "Smoking Status",
    ["No", "Yes"]
)

region = st.selectbox(
    "Region",
    ["Southwest", "Southeast", "Northwest", "Northeast"]
)

# ---------------- Prediction Button ----------------
if st.button("Predict Insurance Charges", use_container_width=True):

    # -------- Validation --------
    if age is None or bmi is None or children is None:
        st.warning("Please fill in all required fields before prediction.")
    else:
        # -------- Encoding --------
        sex_encoded = 0 if sex == "Female" else 1
        smoker_encoded = 0 if smoker == "No" else 1

        region_map = {
            "Southwest": 0,
            "Southeast": 1,
            "Northwest": 2,
            "Northeast": 3
        }
        region_encoded = region_map[region]

        # -------- DataFrame --------
        input_data = pd.DataFrame({
            "age": [age],
            "sex": [sex_encoded],
            "bmi": [bmi],
            "children": [children],
            "smoker": [smoker_encoded],
            "region": [region_encoded]
        })

        # -------- Prediction --------
        input_scaled = scaler.transform(input_data)
        prediction_usd = model.predict(input_scaled)[0]
        prediction_inr = prediction_usd * USD_TO_INR

        # -------- Output --------
        st.subheader(" Prediction Result")

        st.metric(
            label="Estimated Insurance Charge (USD)",
            value=f"$ {prediction_usd:,.2f}"
        )

        st.metric(
            label="Estimated Insurance Charge (INR)",
            value=f"₹ {prediction_inr:,.2f}"
        )

        st.caption("INR value converted from USD using 1 USD ≈ ₹83.00")
