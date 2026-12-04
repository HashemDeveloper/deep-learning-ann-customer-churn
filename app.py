import streamlit as st
import numpy as np
import tensorflow as tf
import pandas as pd
import pickle

from streamlit_regression import show_salary_estimation


def show_classification():

    # Load the trained model
    model = tf.keras.models.load_model('model.h5')

    # Load the geography encoder
    with open('one_hot_encoder.pkl', 'rb') as file:
        label_encoder_geo = pickle.load(file)

    # Load the gender encoder
    with open('label_encoder_genger.pkl', 'rb') as file:
        label_encoder_gender = pickle.load(file)

    # Load the scaler
    with open('scaler.pkl', 'rb') as file:
        scaler = pickle.load(file)

    # Streamlit App
    st.title('Customer Churn Prediction')

    # User input
    geography = st.selectbox(
        'Geography',
        label_encoder_geo.categories_[0],
        key='classification_geography'
    )

    gender = st.selectbox(
        'Gender',
        label_encoder_gender.classes_,
        key='classification_gender'
    )

    age = st.slider('Age', 18, 92, key='classification_age')
    balance = st.number_input('Balance', key='classification_balance')
    credit_score = st.number_input('Credit Score', key='classification_credit_score')
    estimated_salary = st.number_input('Estimated Salary', key='classification_salary')
    tenure = st.slider('Tenure', 0, 10, key='classification_tenure')
    num_of_products = st.slider('Number of Products', 1, 4, key='classification_products')
    has_cr_card = st.selectbox('Has Credit Card', [0, 1], key='classification_credit_card')
    is_active_member = st.selectbox('Is Active', [0, 1], key='classification_active')

    # Prepare the input data
    input_data = pd.DataFrame({
        'CreditScore': [credit_score],
        'Gender': [label_encoder_gender.transform([gender])[0]],
        'Age': [age],
        'Tenure': [tenure],
        'Balance': [balance],
        'NumOfProducts': [num_of_products],
        'HasCrCard': [has_cr_card],
        'IsActiveMember': [is_active_member],
        'EstimatedSalary': [estimated_salary],
    })

    # One-hot encode Geography
    geo_encoded = label_encoder_geo.transform(
        pd.DataFrame({'Geography': [geography]})
    )

    geo_encoded_df = pd.DataFrame(
        geo_encoded,
        columns=label_encoder_geo.get_feature_names_out(['Geography'])
    )

    # Combine one-hot encoded columns with input data
    input_data = pd.concat(
        [input_data.reset_index(drop=True), geo_encoded_df],
        axis=1
    )

    # Scale the input data
    input_data_scaled = scaler.transform(input_data)

    # Predict churn
    prediction = model.predict(input_data_scaled)
    prediction_probability = prediction[0][0]

    # Display probability
    st.write(f'Churn Probability: {prediction_probability:.2f}')

    if prediction_probability > 0.5:
        st.write('Customer is likely to churn')
    else:
        st.write('Customer is not likely to churn')


# Main application
st.set_page_config(page_title="Deep Learning with ANN")

classification_tab, regression_tab = st.tabs([
    "Customer Churn Prediction",
    "Salary Estimation"
])

with classification_tab:
    show_classification()

with regression_tab:
    show_salary_estimation()