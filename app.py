import streamlit as st
import pandas as pd
import numpy as np
import pickle

st.title("Boston Housing Price Prediction Application")

# Load the trained model (make sure 'miit_rf_boston.pkl' is in the same directory)
model = pickle.load(open('miit_rf_boston.pkl', 'rb'))

# Input sliders for each feature
crim = st.slider('CRIM (per capita crime rate by town)', min_value=0.0, max_value=90.0, step=0.01)
zn = st.slider('ZN (proportion of residential land zoned)', min_value=0.0, max_value=100.0, step=0.1)
indus = st.slider('INDUS (proportion of non-retail business acres per town)', min_value=0.0, max_value=30.0, step=0.1)
chas = st.selectbox('CHAS (Charles River dummy variable)', options=[0, 1])  # 0 or 1
nox = st.slider('NOX (nitric oxides concentration)', min_value=0.0, max_value=1.0, step=0.001)
rm = st.slider('RM (average number of rooms per dwelling)', min_value=0.0, max_value=10.0, step=0.01)
age = st.slider('AGE (proportion of owner-occupied units built prior to 1940)', min_value=0.0, max_value=100.0, step=0.1)
dis = st.slider('DIS (weighted distances to employment centers)', min_value=0.0, max_value=15.0, step=0.01)
rad = st.slider('RAD (index of accessibility to radial highways)', min_value=1, max_value=24, step=1)
tax = st.slider('TAX (full-value property tax rate per $10,000)', min_value=100.0, max_value=700.0, step=1.0)
ptratio = st.slider('PTRATIO (pupil-teacher ratio by town)', min_value=10.0, max_value=30.0, step=0.1)
b = st.slider('B (1000(Bk - 0.63)^2 where Bk is the proportion of blacks by town)', min_value=0.0, max_value=400.0, step=0.1)
lstat = st.slider('%LSTAT (lower status of the population)', min_value=0.0, max_value=40.0, step=0.1)

# Creating dictionary from user input
user_dict = {
    'crim': crim,
    'zn': zn,
    'indus': indus,
    'chas': chas,
    'nox': nox,
    'rm': rm,
    'age': age,
    'dis': dis,
    'rad': rad,
    'tax': tax,
    'ptratio': ptratio,
    'b': b,
    'lstat': lstat
}

# Convert dictionary to DataFrame
user_df = pd.DataFrame(user_dict, index=[0])

# Prediction on button click
if st.button('Predict'):
    prediction = model.predict(user_df)
    st.write(f"The predicted house price is: ${np.round(prediction[0] * 100000, 2):,}")


