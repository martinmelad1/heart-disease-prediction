# Heart Disease Prediction using Machine Learning

## Project Overview
This project analyzes and predicts heart disease risk using the UCI Heart Disease dataset. It covers the full machine learning pipeline including data preprocessing, feature selection, dimensionality reduction (PCA), model training, evaluation, hyperparameter tuning, and deployment.

A user-friendly Streamlit web app is also developed for real-time heart disease risk prediction based on user input.

## Features
- Data cleaning and preprocessing (handling missing values, encoding, scaling)
- Exploratory Data Analysis (EDA) with visualizations
- Dimensionality reduction using PCA
- Feature selection using Random Forest importance, Recursive Feature Elimination (RFE), and Chi-Square test
- Supervised learning models: Logistic Regression, Decision Trees, Random Forest, SVM, Gradient Boosting
- Unsupervised learning models: K-Means and Hierarchical Clustering
- Hyperparameter tuning using GridSearchCV
- Model export as a reusable pipeline (`best_heart_disease_pipeline.pkl`)
- Streamlit UI for interactive predictions
- Deployment instructions for running the app locally and exposing it publicly with Ngrok


## Setup Instructions

1. **Clone the repository**  
   ```bash
   git clone https://github.com/yourusername/yourrepo.git
   cd yourrepo

2.python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run ui/heart app.py

