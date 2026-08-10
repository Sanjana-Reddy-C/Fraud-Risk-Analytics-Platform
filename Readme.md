# Intelligent Financial Fraud Detection and Risk Analytics Platform

An end-to-end machine learning platform for detecting fraudulent financial transactions, assigning transaction risk scores, and explaining predictions using Explainable AI.

## Project Overview

Financial fraud detection is a highly imbalanced classification problem where fraudulent transactions represent only a very small proportion of all transactions.

This project develops a complete fraud analytics pipeline:

Dataset
↓
Data Cleaning
↓
Exploratory Data Analysis
↓
Feature Scaling
↓
SMOTE
↓
Machine Learning Models
↓
XGBoost
↓
Fraud Probability
↓
Risk Score
↓
SHAP Explainability
↓
Interactive Streamlit Dashboard

## Dataset

Credit Card Fraud Detection Dataset.

Dataset characteristics:

- 284,807 transactions
- 492 fraudulent transactions
- 30 input features
- 1 target variable
- Fraud rate approximately 0.1727%

The V1-V28 variables are anonymized PCA-transformed features.

## Machine Learning Models

Three models are evaluated:

1. Logistic Regression
2. Random Forest
3. XGBoost

Evaluation metrics:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

## Class Imbalance

Because fraudulent transactions represent only approximately 0.17% of the dataset, SMOTE is applied to the training data.

The test set remains unchanged to provide an unbiased evaluation.

## Explainable AI

SHAP is used to explain individual XGBoost predictions.

The system identifies the transaction features that contributed most strongly to a fraud prediction.

## Risk Scoring

The predicted fraud probability is converted into a 0-100 risk score.

| Score | Risk Level |
|---|---|
| 0-30 | Low |
| 31-60 | Medium |
| 61-80 | High |
| 81-100 | Critical |

## Dashboard

The Streamlit dashboard provides:

- Transaction risk analysis
- Fraud probability
- Risk score
- Risk level
- SHAP explanation
- Fraud analytics
- Transaction distributions
- Model performance comparison

## Technology Stack

### Machine Learning

- Python
- Pandas
- NumPy
- Scikit-Learn
- XGBoost

### Explainable AI

- SHAP

### Data Visualization

- Matplotlib
- Seaborn
- Plotly
- Streamlit

### Imbalanced Learning

- imbalanced-learn
- SMOTE

## Project Structure

```text
Fraud-Risk-Analytics-Platform/

├── data/
│   └── creditcard.csv
│
├── models/
│
├── dashboard/
│   └── app.py
│
├── notebooks/
│
├── reports/
│
├── src/
│
├── eda.py
├── train_model.py
├── predict.py
├── explain.py
├── requirements.txt
├── README.md
└── .gitignore