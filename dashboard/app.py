import os

import pandas as pd
import numpy as np
import streamlit as st
import joblib
import shap
import matplotlib.pyplot as plt
import plotly.express as px


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Financial Fraud Risk Analytics",
    page_icon="💳",
    layout="wide"
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "creditcard.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "xgboost_model.pkl"
)

SCALER_PATH = os.path.join(
    BASE_DIR,
    "models",
    "scaler.pkl"
)

RESULTS_PATH = os.path.join(
    BASE_DIR,
    "models",
    "model_results.csv"
)


# ============================================================
# LOAD RESOURCES
# ============================================================

@st.cache_resource
def load_model():

    return joblib.load(
        MODEL_PATH
    )


@st.cache_resource
def load_scaler():

    return joblib.load(
        SCALER_PATH
    )


@st.cache_data
def load_data():

    return pd.read_csv(
        DATA_PATH
    )


model = load_model()
scaler = load_scaler()
df = load_data()


# ============================================================
# TITLE
# ============================================================

st.title(
    "💳 Intelligent Financial Fraud Detection & Risk Analytics Platform"
)

st.markdown(
    """
    An end-to-end machine learning platform for detecting
    fraudulent financial transactions, assigning risk scores,
    and explaining model predictions using Explainable AI.
    """
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title(
    "Navigation"
)

page = st.sidebar.radio(
    "Select Module",
    [
        "Risk Analyzer",
        "Fraud Analytics",
        "Model Performance",
        "About Project"
    ]
)


# ============================================================
# RISK ANALYZER
# ============================================================

if page == "Risk Analyzer":

    st.header(
        "🔍 Transaction Risk Analyzer"
    )

    transaction_index = st.number_input(
        "Transaction Index",
        min_value=0,
        max_value=len(df) - 1,
        value=0,
        step=1
    )

    transaction = (
        df.drop(
            "Class",
            axis=1
        )
        .iloc[[transaction_index]]
        .copy()
    )

    actual_class = int(
        df.iloc[
            transaction_index
        ]["Class"]
    )

    transaction["Amount"] = scaler.transform(
        transaction[["Amount"]]
    )

    probability = model.predict_proba(
        transaction
    )[0][1]

    prediction = model.predict(
        transaction
    )[0]

    risk_score = round(
        probability * 100
    )

    if risk_score <= 30:
        risk_level = "LOW"

    elif risk_score <= 60:
        risk_level = "MEDIUM"

    elif risk_score <= 80:
        risk_level = "HIGH"

    else:
        risk_level = "CRITICAL"

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Fraud Probability",
        f"{probability * 100:.2f}%"
    )

    col2.metric(
        "Risk Score",
        f"{risk_score}/100"
    )

    col3.metric(
        "Risk Level",
        risk_level
    )

    col4.metric(
        "Model Prediction",
        "FRAUD" if prediction == 1 else "GENUINE"
    )

    st.divider()

    if prediction == 1:

        st.error(
            "🚨 Transaction flagged as potentially fraudulent."
        )

    else:

        st.success(
            "✅ Transaction classified as genuine."
        )

    st.subheader(
        "Transaction Information"
    )

    display_transaction = df.iloc[
        transaction_index
    ]

    st.dataframe(
        display_transaction.to_frame(
            name="Value"
        ),
        use_container_width=True
    )

    st.subheader(
        "🧠 Explainable AI"
    )

    explainer = shap.TreeExplainer(
        model
    )

    shap_values = explainer(
        transaction
    )

    fig, ax = plt.subplots()

    shap.plots.waterfall(
        shap_values[0],
        max_display=12,
        show=False
    )

    st.pyplot(
        fig,
        clear_figure=True
    )

    st.caption(
        "SHAP values show which anonymized transaction features "
        "contributed most strongly to the prediction."
    )

    st.write(
        f"Actual dataset label: "
        f"**{'Fraud' if actual_class == 1 else 'Genuine'}**"
    )


# ============================================================
# FRAUD ANALYTICS
# ============================================================

elif page == "Fraud Analytics":

    st.header(
        "📊 Fraud Analytics Dashboard"
    )

    total_transactions = len(df)

    fraud_transactions = int(
        df["Class"].sum()
    )

    genuine_transactions = (
        total_transactions -
        fraud_transactions
    )

    fraud_rate = (
        fraud_transactions /
        total_transactions
    ) * 100

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Transactions",
        f"{total_transactions:,}"
    )

    col2.metric(
        "Fraud Transactions",
        f"{fraud_transactions:,}"
    )

    col3.metric(
        "Genuine Transactions",
        f"{genuine_transactions:,}"
    )

    col4.metric(
        "Fraud Rate",
        f"{fraud_rate:.4f}%"
    )

    st.divider()

    # --------------------------------------------------------
    # CLASS DISTRIBUTION
    # --------------------------------------------------------

    class_data = (
        df["Class"]
        .value_counts()
        .reset_index()
    )

    class_data.columns = [
        "Class",
        "Count"
    ]

    class_data["Label"] = class_data[
        "Class"
    ].map({
        0: "Genuine",
        1: "Fraud"
    })

    fig1 = px.bar(
        class_data,
        x="Label",
        y="Count",
        title="Fraud vs Genuine Transactions"
    )

    st.plotly_chart(
        fig1,
        use_container_width=True
    )

    # --------------------------------------------------------
    # AMOUNT DISTRIBUTION
    # --------------------------------------------------------

    fig2 = px.histogram(
        df,
        x="Amount",
        color="Class",
        nbins=50,
        title="Transaction Amount Distribution"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    # --------------------------------------------------------
    # TIME DISTRIBUTION
    # --------------------------------------------------------

    fig3 = px.histogram(
        df,
        x="Time",
        color="Class",
        nbins=50,
        title="Transaction Timeline"
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )

    # --------------------------------------------------------
    # FRAUD AMOUNT
    # --------------------------------------------------------

    fraud_df = df[
        df["Class"] == 1
    ]

    fig4 = px.histogram(
        fraud_df,
        x="Amount",
        nbins=40,
        title="Fraud Transaction Amount Distribution"
    )

    st.plotly_chart(
        fig4,
        use_container_width=True
    )


# ============================================================
# MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    st.header(
        "🤖 Machine Learning Model Performance"
    )

    results = pd.read_csv(
        RESULTS_PATH
    )

    st.dataframe(
        results.style.format({
            "Accuracy": "{:.4f}",
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "F1 Score": "{:.4f}",
            "ROC-AUC": "{:.4f}"
        }),
        use_container_width=True
    )

    st.subheader(
        "F1 Score Comparison"
    )

    fig1 = px.bar(
        results,
        x="Model",
        y="F1 Score",
        title="F1 Score by Model"
    )

    st.plotly_chart(
        fig1,
        use_container_width=True
    )

    st.subheader(
        "ROC-AUC Comparison"
    )

    fig2 = px.bar(
        results,
        x="Model",
        y="ROC-AUC",
        title="ROC-AUC by Model"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    st.subheader(
        "Precision vs Recall"
    )

    fig3 = px.scatter(
        results,
        x="Recall",
        y="Precision",
        text="Model",
        size="F1 Score",
        title="Precision vs Recall"
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )


# ============================================================
# ABOUT
# ============================================================

elif page == "About Project":

    st.header(
        "📘 About the Project"
    )

    st.markdown(
        """
        ### Intelligent Financial Fraud Detection and Risk Analytics Platform

        This project implements an end-to-end machine learning
        pipeline for financial fraud detection.

        **Machine Learning**

        - Logistic Regression
        - Random Forest
        - XGBoost

        **Class Imbalance**

        - SMOTE

        **Explainable AI**

        - SHAP

        **Visualization**

        - Plotly
        - Streamlit
        - Matplotlib
        - Seaborn

        **Dataset**

        The Credit Card Fraud Detection dataset contains
        284,807 transactions, including 492 fraudulent
        transactions.

        **Key Capabilities**

        - Fraud probability prediction
        - Transaction risk scoring
        - Fraud analytics
        - Model comparison
        - Explainable AI
        - Interactive dashboard
        """
    )