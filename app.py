# import streamlit as st
# import pandas as pd 
# import numpy as np
# import tensorflow as tf
# from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler
# import pickle

# model = tf.keras.models.load_model('churn_model.h5')
# scaler = pickle.load(open('scaler.pkl', 'rb'))
# ohe = pickle.load(open('onehot_encoder_geography.pkl', 'rb'))
# label_encoder = pickle.load(open('label_encoder_gender.pkl', 'rb'))

# # title of streamlit app
# st.title("Customer Churn Prediction App")

# geography = st.selectbox("Select Geography", ohe.categories_[0])
# gender = st.selectbox("Select Gender", label_encoder.classes_)
# age = st.slider("Age", 18, 100)
# balance = st.number_input("Balance", min_value=0.0)
# num_of_products = st.slider("Number of Products", 1, 4)
# has_cr_card = st.selectbox("Has Credit Card", ['Yes', 'No'])
# is_active_member = st.selectbox("Is Active Member", ['Yes', 'No'])
# estimated_salary = st.number_input("Estimated Salary", min_value=0.0)
# tenure = st.slider("Tenure", 0, 10)
# credit_score = st.slider("Credit Score", 300, 850)

# input_df = pd.DataFrame({
#     "CreditScore": [credit_score],
#     "Gender": [label_encoder.transform([gender])[0]],
#     "Age": [age],
#     "Tenure": [tenure],
#     "Balance": [balance],
#     "Geography": [geography],
#     "NumOfProducts": [num_of_products],
#     "HasCrCard": [1 if has_cr_card == "Yes" else 0],
#     "IsActiveMember": [1 if is_active_member == "Yes" else 0],
#     "EstimatedSalary": [estimated_salary]
# })

# geo_encoded = ohe.transform(input_df[['Geography']])
# geo_df = pd.DataFrame(geo_encoded, columns=ohe.get_feature_names_out(['Geography']))
# input_df = pd.concat([input_df.reset_index(drop=True), geo_df], axis=1)
# input_df = input_df.drop(['Geography'], axis=1)

# input_df = scaler.transform(input_df)
# model_prediction = model.predict(input_df)
# churn_probability = model_prediction[0][0]

# st.write(f"Churn Probability: {churn_probability:.2f}")
# if churn_probability > 0.5:
#     st.write("The customer is likely to churn.")
# else:
#     st.write("The customer is unlikely to churn.")

#! Better version of the above code in app.py
import streamlit as st
import pandas as pd 
import tensorflow as tf
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler
import pickle
import numpy as np

# Load model and encoders
model = tf.keras.models.load_model('churn_model.h5')
scaler = pickle.load(open('scaler.pkl', 'rb'))
ohe = pickle.load(open('onehot_encoder_geography.pkl', 'rb'))
label_encoder = pickle.load(open('label_encoder_gender.pkl', 'rb'))

# App title
st.set_page_config(page_title="Customer Churn Prediction", page_icon="📊", layout="centered")
st.title("📉 Customer Churn Prediction App")
st.markdown("Use this interactive tool to predict whether a customer is likely to churn based on their details.")

# Sidebar for inputs
st.sidebar.header("📝 Customer Information")
geography = st.sidebar.selectbox("🌍 Select Geography", ohe.categories_[0])
gender = st.sidebar.selectbox("👤 Select Gender", label_encoder.classes_)
age = st.sidebar.slider("🎂 Age", 18, 100, 30)
balance = st.sidebar.number_input("💰 Balance", min_value=0.0, value=50000.0)
num_of_products = st.sidebar.slider("🛍️ Number of Products", 1, 4, 1)
has_cr_card = st.sidebar.radio("💳 Has Credit Card", ['Yes', 'No'])
is_active_member = st.sidebar.radio("✅ Is Active Member", ['Yes', 'No'])
estimated_salary = st.sidebar.number_input("💵 Estimated Salary", min_value=0.0, value=50000.0)
tenure = st.sidebar.slider("📅 Tenure (Years)", 0, 10, 5)
credit_score = st.sidebar.slider("📊 Credit Score", 300, 850, 600)

# Prepare dataframe
input_df = pd.DataFrame({
    "CreditScore": [credit_score],
    "Gender": [label_encoder.transform([gender])[0]],
    "Age": [age],
    "Tenure": [tenure],
    "Balance": [balance],
    "Geography": [geography],
    "NumOfProducts": [num_of_products],
    "HasCrCard": [1 if has_cr_card == "Yes" else 0],
    "IsActiveMember": [1 if is_active_member == "Yes" else 0],
    "EstimatedSalary": [estimated_salary]
})

# Encode categorical
geo_encoded = ohe.transform(input_df[['Geography']])
geo_df = pd.DataFrame(geo_encoded, columns=ohe.get_feature_names_out(['Geography']))
input_df = pd.concat([input_df.reset_index(drop=True), geo_df], axis=1)
input_df = input_df.drop(['Geography'], axis=1)

# Scale
input_scaled = scaler.transform(input_df)

# Prediction
model_prediction = model.predict(input_scaled)
churn_probability = float(model_prediction[0][0])

# Results section
st.subheader("🔎 Prediction Results")
st.metric(label="Churn Probability", value=f"{churn_probability:.2%}")

# Progress bar visualization
st.progress(churn_probability)

# Fancy interpretation
if churn_probability > 0.5:
    st.error("🚨 The customer is **likely to churn.** Immediate retention actions are recommended.")
else:
    st.success("✅ The customer is **unlikely to churn.** Keep maintaining engagement.")

# Extra details
with st.expander("📊 View Input Data"):
    st.write(pd.DataFrame(input_df))

st.caption("⚡ Powered by Deep Learning | Streamlit App")
