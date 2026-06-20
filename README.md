# Week 3 – Machine Learning Fundamentals, Model Training & Prediction System

This repository is part of my roadmap to becoming a Machine Learning Engineer.

## 🎯 Roadmap Goal
Learning Data Science and Machine Learning step by step.
Week 3 focuses on core ML concepts, model training, evaluation, and building a prediction system.

## 📊 Dataset
**House Price Prediction Dataset** – 2000 records with features like Area, Bedrooms, Bathrooms, Floors, YearBuilt, Location, Condition, and Garage.

## 📁 Project Structure
Week3-ML-Prediction-System/
├── House_Price_Prediction_Dataset.csv
├── week 3.ipynb
├── app.py
├── regression_model.pkl
├── classification_model.pkl
├── scaler_regression.pkl
├── scaler_classification.pkl
├── le_location.pkl
├── le_condition.pkl
├── le_garage.pkl
├── le_category.pkl
└── README.md

## 🔍 What I Did
- Loaded and explored the House Price dataset
- Cleaned and encoded categorical features (Location, Condition, Garage)
- Performed EDA with histograms, scatterplots, and heatmaps
- Trained a **Linear Regression** model to predict exact house price
- Trained a **Logistic Regression** model to classify price category (Low/Medium/High)
- Evaluated both models using MAE, MSE, R2 Score, Accuracy, Confusion Matrix
- Built a prediction system for new house inputs
- Saved trained models using joblib
- Built an interactive Streamlit app for live predictions

## 📈 Model Performance
- **Regression Model:** Linear Regression (evaluated with MAE, MSE, R2 Score)
- **Classification Model:** Logistic Regression (evaluated with Accuracy, Confusion Matrix)

## 🛠️ Technologies Used
- Python 3
- Scikit-learn
- Pandas & NumPy
- Matplotlib & Seaborn
- Streamlit
- Joblib
- Jupyter Notebook
- Git & GitHub

## 🚀 How to Run
1. Clone this repository
2. Install requirements: `pip install -r requirements.txt`
3. Run the dashboard: `streamlit run app.py`

## 📅 Weekly Progress
- ✅ Week 1 – Python Foundation & Git
- ✅ Week 2 – Data Analysis & Visualization
- ✅ Week 3 – Machine Learning & Prediction System
- ⏳ Week 4 – Coming soon...
