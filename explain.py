import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt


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
# SELECT FRAUD TRANSACTION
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


# ============================================================
# SHAP
# ============================================================

explainer = shap.TreeExplainer(
    model
)

shap_values = explainer(
    transaction
)


# ============================================================
# PRINT TOP FEATURES
# ============================================================

values = shap_values.values[0]

feature_importance = pd.DataFrame({
    "Feature": transaction.columns,
    "SHAP Value": values,
    "Absolute SHAP": abs(values)
})

feature_importance = (
    feature_importance
    .sort_values(
        "Absolute SHAP",
        ascending=False
    )
)

print("=" * 60)
print("SHAP EXPLANATION")
print("=" * 60)

print(
    feature_importance[
        ["Feature", "SHAP Value"]
    ].head(10).to_string(index=False)
)


# ============================================================
# WATERFALL PLOT
# ============================================================

shap.plots.waterfall(
    shap_values[0],
    max_display=15,
    show=False
)

plt.tight_layout()

plt.savefig(
    "reports/shap_explanation.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()

print("\nSHAP explanation saved to:")
print("reports/shap_explanation.png")