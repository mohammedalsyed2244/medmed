import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Load the trained model
try:
    with open('random_forest_model.pkl', 'rb') as f:
        model = pickle.load(f)
except FileNotFoundError:
    st.error("Model file 'random_forest_model.pkl' not found. Please train and save the model first.")
    st.stop()

# Define feature names based on x_train
feature_names = [
    'Days Until Expiry',
    'Storage Temperature (°C)',
    'Warning Labels Present',
    'Dissolution Rate (%)',
    'Disintegration Time (minutes)',
    'Impurity Level (%)',
    'Assay Purity (%)'
]

# Streamlit App Title
st.title('Medicine Quality Prediction App')
st.write('Enter the details of the medicine to predict if it is Safe or Not Safe.')

# Input fields for features
with st.sidebar:
    st.header('Input Features')
    days_until_expiry = st.slider('Days Until Expiry', 0, 1000, 300)
    storage_temp = st.slider('Storage Temperature (°C)', 0.0, 40.0, 25.0)
    warning_labels = st.selectbox('Warning Labels Present', [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')
    dissolution_rate = st.slider('Dissolution Rate (%)', 0.0, 100.0, 75.0)
    disintegration_time = st.slider('Disintegration Time (minutes)', 0.0, 60.0, 15.0)
    impurity_level = st.slider('Impurity Level (%)', 0.0, 20.0, 5.0)
    assay_purity = st.slider('Assay Purity (%)', 80.0, 100.0, 98.0)

# Create a DataFrame from inputs
input_data = pd.DataFrame([[days_until_expiry, storage_temp, warning_labels,
                            dissolution_rate, disintegration_time, impurity_level, assay_purity]],
                            columns=feature_names)

st.subheader('Input Data')
st.write(input_data)

# Make prediction
if st.button('Predict'):
    prediction = model.predict(input_data)
    prediction_proba = model.predict_proba(input_data)

    # Map prediction to meaningful labels
    prediction_label = 'Safe' if prediction[0] == 1 else 'Not Safe'

    st.subheader('Prediction')
    if prediction[0] == 1:
        st.success(f'The medicine is predicted to be: {prediction_label}')
    else:
        st.error(f'The medicine is predicted to be: {prediction_label}')

    st.subheader('Prediction Probability')
    st.write(f'Probability of Not Safe: {prediction_proba[0][0]:.2f}')
    st.write(f'Probability of Safe: {prediction_proba[0][1]:.2f}')