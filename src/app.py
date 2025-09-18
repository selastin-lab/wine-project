# src/app.py
import streamlit as st
import pandas as pd
import joblib
import os
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset and model
DATA_PATH = os.path.join(os.path.dirname(__file__), '../data/winequality-red.csv')
df = pd.read_csv(DATA_PATH, sep=';')
MODEL_PATH = os.path.join(os.path.dirname(__file__), '../models/wine_model.pkl')
model = joblib.load(MODEL_PATH)

st.set_page_config(page_title="Wine Quality Prediction 🍷", layout="centered")
st.title("Wine Quality Prediction")

# User input
def user_input_features():
    fixed_acidity = st.number_input("Fixed Acidity", 0.0, 20.0, 7.4)
    volatile_acidity = st.number_input("Volatile Acidity", 0.0, 2.0, 0.7)
    citric_acid = st.number_input("Citric Acid", 0.0, 1.0, 0.0)
    residual_sugar = st.number_input("Residual Sugar", 0.0, 20.0, 1.9)
    chlorides = st.number_input("Chlorides", 0.0, 0.5, 0.076)
    free_sulfur_dioxide = st.number_input("Free Sulfur Dioxide", 0.0, 100.0, 11.0)
    total_sulfur_dioxide = st.number_input("Total Sulfur Dioxide", 0.0, 300.0, 34.0)
    density = st.number_input("Density", 0.990, 1.005, 0.9978)
    pH = st.number_input("pH", 2.0, 5.0, 3.51)
    sulphates = st.number_input("Sulphates", 0.0, 2.0, 0.56)
    alcohol = st.number_input("Alcohol", 8.0, 15.0, 9.4)
    data = {
        'fixed acidity': fixed_acidity,
        'volatile acidity': volatile_acidity,
        'citric acid': citric_acid,
        'residual sugar': residual_sugar,
        'chlorides': chlorides,
        'free sulfur dioxide': free_sulfur_dioxide,
        'total sulfur dioxide': total_sulfur_dioxide,
        'density': density,
        'pH': pH,
        'sulphates': sulphates,
        'alcohol': alcohol
    }
    return pd.DataFrame([data])

input_df = user_input_features()
if st.button("Predict Quality"):
    prediction = model.predict(input_df)
    st.success(f"The predicted wine quality is: {prediction[0]}")

# Visualizations
st.header("Wine Dataset Visualizations")

# Correlation Heatmap
st.subheader("Feature Correlation Heatmap")
fig, ax = plt.subplots(figsize=(10,8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f", ax=ax)
st.pyplot(fig)

# Feature Importance
st.subheader("Feature Importance")
X = df.drop('quality', axis=1)
y = df['quality']
model.fit(X, y)  # retrain for importance
fig2, ax2 = plt.subplots(figsize=(10,6))
sns.barplot(x=model.feature_importances_, y=X.columns, ax=ax2)
st.pyplot(fig2)
