import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)

from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier


# ============================================================
# CREATE MODEL DIRECTORY
# ============================================================

os.makedirs("models", exist_ok=True)


# ============================================================
# LOAD DATASET
# ============================================================

print("=" * 60)
print("LOADING DATASET")
print("=" * 60)

df = pd.read_csv("data/creditcard.csv")

print("Dataset Shape:", df.shape)


# ============================================================
# FEATURES AND TARGET
# ============================================================

X = df.drop("Class", axis=1)
y = df["Class"]

feature_columns = X.columns.tolist()


# ============================================================
# TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples :", len(X_test))


# ============================================================
# SCALE AMOUNT
# ============================================================

scaler = StandardScaler()

X_train = X_train.copy()
X_test = X_test.copy()

X_train["Amount"] = scaler.fit_transform(
    X_train[["Amount"]]
)

X_test["Amount"] = scaler.transform(
    X_test[["Amount"]]
)


# ============================================================
# SMOTE
# ============================================================

print("\n" + "=" * 60)
print("BEFORE SMOTE")
print("=" * 60)

print(y_train.value_counts())

smote = SMOTE(
    random_state=42
)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train,
    y_train
)

print("\n" + "=" * 60)
print("AFTER SMOTE")
print("=" * 60)

print(y_train_smote.value_counts())


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate_model(model, name):

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test,
        probabilities
    )

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    return {
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc
    }


# ============================================================
# LOGISTIC REGRESSION
# ============================================================

print("\nTraining Logistic Regression...")

lr = LogisticRegression(
    max_iter=5000,
    solver="lbfgs"
)

lr.fit(
    X_train_smote,
    y_train_smote
)

lr_results = evaluate_model(
    lr,
    "Logistic Regression"
)


# ============================================================
# RANDOM FOREST
# ============================================================

print("\nTraining Random Forest...")

rf = RandomForestClassifier(
    n_estimators=50,
    random_state=42,
    n_jobs=-1
)

rf.fit(
    X_train_smote,
    y_train_smote
)

rf_results = evaluate_model(
    rf,
    "Random Forest"
)


# ============================================================
# XGBOOST
# ============================================================

print("\nTraining XGBoost...")

xgb = XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
    tree_method="hist",
    eval_metric="logloss"
)

xgb.fit(
    X_train_smote,
    y_train_smote
)

xgb_results = evaluate_model(
    xgb,
    "XGBoost"
)


# ============================================================
# MODEL COMPARISON
# ============================================================

results = pd.DataFrame([
    lr_results,
    rf_results,
    xgb_results
])

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(
    results.to_string(index=False)
)


# ============================================================
# SAVE MODEL RESULTS
# ============================================================

results.to_csv(
    "models/model_results.csv",
    index=False
)


# ============================================================
# SAVE XGBOOST MODEL
# ============================================================

joblib.dump(
    xgb,
    "models/xgboost_model.pkl"
)


# ============================================================
# SAVE SCALER
# ============================================================

joblib.dump(
    scaler,
    "models/scaler.pkl"
)


# ============================================================
# SAVE FEATURE NAMES
# ============================================================

joblib.dump(
    feature_columns,
    "models/feature_columns.pkl"
)


# ============================================================
# SAVE TEST DATA
# ============================================================

X_test.to_csv(
    "models/X_test.csv",
    index=False
)

y_test.to_csv(
    "models/y_test.csv",
    index=False
)


print("\n" + "=" * 60)
print("TRAINING COMPLETED")
print("=" * 60)

print("Saved:")
print("models/xgboost_model.pkl")
print("models/scaler.pkl")
print("models/feature_columns.pkl")
print("models/model_results.csv")