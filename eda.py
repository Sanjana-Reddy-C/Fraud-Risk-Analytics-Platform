import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# LOAD DATASET
# ============================================================

df = pd.read_csv("data/creditcard.csv")

print("=" * 60)
print("DATASET SHAPE")
print("=" * 60)
print(df.shape)

print("\n" + "=" * 60)
print("COLUMN NAMES")
print("=" * 60)
print(df.columns.tolist())

print("\n" + "=" * 60)
print("CLASS DISTRIBUTION")
print("=" * 60)
print(df["Class"].value_counts())

print("\n" + "=" * 60)
print("MISSING VALUES")
print("=" * 60)
print(df.isnull().sum())

print("\nTotal Missing Values:",
      df.isnull().sum().sum())

print("\n" + "=" * 60)
print("STATISTICAL SUMMARY")
print("=" * 60)
print(df.describe())

# ============================================================
# FRAUD PERCENTAGE
# ============================================================

fraud_percentage = (
    df["Class"].value_counts()[1] / len(df)
) * 100

print(
    "\nFraud Percentage:",
    round(fraud_percentage, 4),
    "%"
)

# ============================================================
# CHART 1 - FRAUD VS GENUINE
# ============================================================

plt.figure(figsize=(8, 5))

sns.countplot(
    x="Class",
    data=df
)

plt.title("Fraud vs Genuine Transactions")
plt.xlabel("Class (0 = Genuine, 1 = Fraud)")
plt.ylabel("Transaction Count")

plt.tight_layout()
plt.show()

# ============================================================
# CHART 2 - FRAUD AMOUNT DISTRIBUTION
# ============================================================

fraud = df[df["Class"] == 1]

plt.figure(figsize=(8, 5))

plt.hist(
    fraud["Amount"],
    bins=50
)

plt.title("Fraud Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()

# ============================================================
# CHART 3 - TRANSACTION TIME
# ============================================================

plt.figure(figsize=(8, 5))

plt.hist(
    df["Time"],
    bins=50
)

plt.title("Transaction Time Distribution")
plt.xlabel("Time")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()

print("\nEDA completed successfully.")