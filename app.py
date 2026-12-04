import streamlit as st
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
import pandas as pd
import pickle


## load the trained model
model = tf.keras.models.load_model('model.h5')

## load the encoder and scaler
with open('one_hot_encoder.pkl', 'rb') as file:
    label_encoder_geo=pickle.load(file)

## Gender
with open('label_encoder_genger.pkl', 'rb') as file:
    label_encoder_gender=pickle.load(file)

## Scaler
with open('scaler.pkl', 'rb') as file:
    scaler=pickle.load(file)
print(scaler.feature_names_in_)

## streamlit app
st.title('Customer Churn Prediction')

# User input
geograpy = st.selectbox('Geography', label_encoder_geo.categories_[0])
gender = st.selectbox('Gender', label_encoder_gender.classes_)
age = st.slider('Age', 18, 92)
balance = st.number_input('Balance')
credit_score = st.number_input('Credit Score')
estimated_salary = st.number_input('Estimated Salary')
tenure = st.slider('Tenure', 0, 10)
num_of_products = st.slider('Number of Products', 1, 4)
has_cr_card = st.selectbox('Has Credit Card', [0, 1])
is_active_member = st.selectbox('Is Active', [0, 1])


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

## One-hot encode 'Geography'
geo_encoded = label_encoder_geo.transform([[geograpy]])
geo_encoded_df = pd.DataFrame(geo_encoded, columns=label_encoder_geo.get_feature_names_out(['Geography']))

## Combine one-hot encoded columns with input data
input_data = pd.concat([input_data.reset_index(drop=True), geo_encoded_df], axis=1)

## Scale the input data
input_data_scaled = scaler.transform(input_data)

## Predict churn
prediction = model.predict(input_data_scaled)
prediction_probability = prediction[0][0]

## Probability value
st.write(f'Churn Probability: {prediction_probability:.2f}')

if  prediction_probability > 0.5:
    st.write('Custer is likely to Churn')
else:
    st.write('Custer is not likely to Churn')