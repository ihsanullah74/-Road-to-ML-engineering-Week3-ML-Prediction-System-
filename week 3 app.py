import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Page config
st.set_page_config(page_title="House Price Prediction System", layout="wide")
st.title("House Price Prediction System")
st.markdown("Predict house prices and price categories using Machine Learning.")

# Load data and models
@st.cache_data
def load_data():
    df = pd.read_csv("House_Price_Prediction_Dataset.csv")
    return df

@st.cache_resource
def load_models():
    lr = joblib.load("regression_model.pkl")
    log_reg = joblib.load("classification_model.pkl")
    scaler = joblib.load("scaler_regression.pkl")
    scaler_c = joblib.load("scaler_classification.pkl")
    le_location = joblib.load("le_location.pkl")
    le_condition = joblib.load("le_condition.pkl")
    le_garage = joblib.load("le_garage.pkl")
    le_category = joblib.load("le_category.pkl")
    return lr, log_reg, scaler, scaler_c, le_location, le_condition, le_garage, le_category

df = load_data()
lr, log_reg, scaler, scaler_c, le_location, le_condition, le_garage, le_category = load_models()

# Sidebar - Dataset Overview
st.sidebar.header("Dataset Overview")
st.sidebar.write("Total Records:", len(df))
st.sidebar.write("Average Price:", round(df['Price'].mean(), 2))
st.sidebar.write("Min Price:", df['Price'].min())
st.sidebar.write("Max Price:", df['Price'].max())

st.markdown("---")

# Dataset Preview
st.subheader("Dataset Preview")
st.dataframe(df.head(10), use_container_width=True)

st.markdown("---")

# Model Info
st.subheader("Model Information")
c1, c2 = st.columns(2)
with c1:
    st.markdown("**Regression Model:** Linear Regression")
    st.markdown("Predicts the exact house price.")
with c2:
    st.markdown("**Classification Model:** Logistic Regression")
    st.markdown("Predicts price category: Low, Medium, or High.")

st.markdown("---")

# Prediction Section
st.subheader("Make a Prediction")

col1, col2, col3, col4 = st.columns(4)
with col1:
    area = st.number_input("Area (sq ft)", min_value=200, max_value=10000, value=2000)
    bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3)
with col2:
    bathrooms = st.number_input("Bathrooms", min_value=1, max_value=10, value=2)
    floors = st.number_input("Floors", min_value=1, max_value=5, value=1)
with col3:
    year_built = st.number_input("Year Built", min_value=1950, max_value=2026, value=2010)
    location = st.selectbox("Location", df['Location'].unique())
with col4:
    condition = st.selectbox("Condition", df['Condition'].unique())
    garage = st.selectbox("Garage", df['Garage'].unique())

if st.button("Predict Price"):
    location_enc = le_location.transform([location])[0]
    condition_enc = le_condition.transform([condition])[0]
    garage_enc = le_garage.transform([garage])[0]

    input_data = pd.DataFrame([[area, bedrooms, bathrooms, floors,
                                 year_built, location_enc, condition_enc, garage_enc]],
        columns=['Area','Bedrooms','Bathrooms','Floors','YearBuilt','Location','Condition','Garage'])

    # Regression prediction
    input_scaled = scaler.transform(input_data)
    predicted_price = lr.predict(input_scaled)[0]

    # Classification prediction
    input_scaled_c = scaler_c.transform(input_data)
    predicted_category = log_reg.predict(input_scaled_c)[0]
    predicted_category_label = le_category.inverse_transform([predicted_category])[0]

    st.success(f"Predicted Price: {round(predicted_price, 2)}")
    st.info(f"Predicted Price Category: {predicted_category_label}")

st.markdown("---")

# Visualizations
st.subheader("Model Performance & Insights")

col5, col6 = st.columns(2)
with col5:
    st.markdown("**Price Distribution**")
    fig, ax = plt.subplots(figsize=(5,3))
    sns.histplot(df['Price'], bins=30, color='teal', kde=True, ax=ax)
    ax.set_xlabel("Price")
    st.pyplot(fig)

with col6:
    st.markdown("**Area vs Price**")
    fig, ax = plt.subplots(figsize=(5,3))
    sns.scatterplot(x='Area', y='Price', data=df, hue='Condition', palette='Set2', ax=ax)
    st.pyplot(fig)

st.markdown("**Correlation Heatmap**")
fig, ax = plt.subplots(figsize=(9,5))
numeric_df = df.select_dtypes(include=np.number)
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt='.2f', ax=ax)
st.pyplot(fig)

st.markdown("---")
st.caption("Week 3 - ML Prediction System | Ihsanullah Tanoli")