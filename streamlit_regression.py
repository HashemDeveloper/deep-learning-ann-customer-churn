import streamlit as st
import numpy as np
import tensorflow as tf
import pandas as pd
import pickle


def show_salary_estimation():

    # Load the trained regression model
    model = tf.keras.models.load_model('regression_model.keras')

    # Load the geography encoder
    with open('regression_geo_encoder.pkl', 'rb') as file:
        onehot_encoder_geo = pickle.load(file)

    # Load the gender encoder
    with open('regression_gender_encoder.pkl', 'rb') as file:
        label_encoder_gender = pickle.load(file)

    # Load the regression scaler
    with open('regression_scaler.pkl', 'rb') as file:
        scaler = pickle.load(file)

    # Streamlit App
    st.title("Estimated Salary Prediction")

    # User input
    geography = st.selectbox(
        'Geography',
        onehot_encoder_geo.categories_[0],
        key='regression_geography'
    )

    gender = st.selectbox(
        'Gender',
        label_encoder_gender.classes_,
        key='regression_gender'
    )

    age = st.slider('Age', 18, 92, key='regression_age')
    balance = st.number_input('Balance', key='regression_balance')
    credit_score = st.number_input('Credit Score', key='regression_credit_score')
    exited = st.selectbox('Exited', [0, 1], key='regression_exited')
    tenure = st.slider('Tenure', 0, 10, key='regression_tenure')
    num_of_products = st.slider('Number of Products', 1, 4, key='regression_products')
    has_cr_card = st.selectbox('Has Credit Card', [0, 1], key='regression_credit_card')
    is_active_member = st.selectbox('Is Active', [0, 1], key='regression_active')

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
        'Exited': [exited],
    })

    # One-hot encode Geography
    geo_encoded = onehot_encoder_geo.transform(
        pd.DataFrame({'Geography': [geography]})
    ).toarray()

    geo_encoded_df = pd.DataFrame(
        geo_encoded,
        columns=onehot_encoder_geo.get_feature_names_out(['Geography'])
    )

    # Combine one-hot encoded columns with input data
    input_data = pd.concat(
        [input_data.reset_index(drop=True), geo_encoded_df],
        axis=1
    )

    # Scale the input data
    input_data_scaled = scaler.transform(input_data)

    # Predict salary
    prediction = model.predict(input_data_scaled)
    prediction_salary = prediction[0][0]

    st.write(f"Predicted Salary: ${prediction_salary:,.2f}")


if __name__ == "__main__":
    show_salary_estimation()