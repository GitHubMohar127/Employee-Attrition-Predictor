import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model, scaler, and feature names
model = joblib.load('xgb_model.pkl')
scaler = joblib.load('scaler.pkl')
features = joblib.load('features.pkl')

st.title("🔍 Employee Attrition Predictor")

st.markdown("Fill in the employee details to predict attrition risk.")

# Sidebar inputs (customize as needed)
age = st.number_input('Age', min_value=18, max_value=60, value=30)
monthly_income = st.number_input('Monthly Income', min_value=1000, max_value=20000, value=5000)
distance_from_home = st.slider('Distance From Home (km)', 1, 30, 5)
years_at_company = st.number_input('Years at Company', 0, 40, 5)
total_working_years = st.number_input('Total Working Years', 0, 40, 10)
high_overtime = st.selectbox('OverTime Risk', ['No', 'Yes'])
job_satisfaction = st.selectbox('Job Satisfaction (1=Low, 4=High)', [1, 2, 3, 4])

# Create dataframe
input_dict = {
    'Age': age,
    'MonthlyIncome': monthly_income,
    'DistanceFromHome': distance_from_home,
    'YearsAtCompany': years_at_company,
    'TotalWorkingYears': total_working_years,
    'HighOvertimeRisk': 1 if high_overtime == 'Yes' else 0,
    'JobSatisfaction': job_satisfaction,
    'CompanyTenureRatio': years_at_company / age
}

# Load a template row with all features
input_df = pd.DataFrame([input_dict])

# Add missing columns (after one-hot encoding and feature engineering)
for col in features:
    if col not in input_df.columns:
        input_df[col] = 0

input_df = input_df[features]  # Match model input shape

# Scale
input_scaled = scaler.transform(input_df)

# Predict
if st.button('Predict'):
    prediction = model.predict(input_scaled)[0]
    prob = model.predict_proba(input_scaled)[0][1]

    if prediction == 1:
        st.error(f"⚠️ High Risk of Attrition (Probability: {prob:.2f})")
    else:
        st.success(f"✅ Low Risk of Attrition (Probability: {prob:.2f})")
