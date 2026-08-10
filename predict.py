import pandas as pd
import joblib


# ============================================================
# LOAD MODEL
# ============================================================

model = joblib.load(
    "models/xgboost_model.pkl"
)

scaler = joblib.load(
    "models/scaler.pkl"
)


# ============================================================
# LOAD DATASET
# ============================================================

df = pd.read_csv(
    "data/creditcard.csv"
)


# ============================================================
# SELECT A FRAUD TRANSACTION
# ============================================================

transaction = (
    df[df["Class"] == 1]
    .drop("Class", axis=1)
    .iloc[[0]]
    .copy()
)


# ============================================================
# SCALE AMOUNT
# ============================================================

transaction["Amount"] = scaler.transform(
    transaction[["Amount"]]
)


# ============================================================
# PREDICTION
# ============================================================

probability = model.predict_proba(
    transaction
)[0][1]

prediction = model.predict(
    transaction
)[0]


# ============================================================
# RISK SCORE
# ============================================================

risk_score = round(
    probability * 100
)


# ============================================================
# RISK LEVEL
# ============================================================

if risk_score <= 30:
    risk_level = "LOW"

elif risk_score <= 60:
    risk_level = "MEDIUM"

elif risk_score <= 80:
    risk_level = "HIGH"

else:
    risk_level = "CRITICAL"


# ============================================================
# RESULT
# ============================================================

print("=" * 60)
print("FINANCIAL FRAUD RISK ANALYSIS")
print("=" * 60)

print(
    f"Fraud Probability : {probability * 100:.2f}%"
)

print(
    f"Risk Score        : {risk_score}/100"
)

print(
    f"Risk Level        : {risk_level}"
)

print(
    "Prediction        :",
    "FRAUD" if prediction == 1 else "GENUINE"
)

print("=" * 60)