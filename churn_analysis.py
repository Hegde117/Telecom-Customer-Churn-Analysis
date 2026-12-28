"""Telecom customer churn analysis. Run: python churn_analysis.py"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("images", exist_ok=True)

df = pd.read_csv("telco_churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print("Blank TotalCharges:", df["TotalCharges"].isna().sum())
df["TotalCharges"] = df["TotalCharges"].fillna(0)  # new customers, not billed yet
df["churned"] = (df["Churn"] == "Yes").astype(int)
df["tenure_group"] = pd.cut(df["tenure"], [-1, 12, 24, 48, 72],
                            labels=["0-12 months", "13-24", "25-48", "49-72"])
print(f"Customers: {len(df)}, churn rate: {df['churned'].mean():.1%}")

for col in ["Contract", "tenure_group", "PaymentMethod", "InternetService"]:
    rate = df.groupby(col, observed=True)["churned"].mean() * 100
    print("\n", rate.round(1))
    rate.plot.barh(figsize=(8, 4), title=f"Churn rate (%) by {col}", color="#2f6f9f")
    plt.tight_layout()
    plt.savefig(f"images/churn_by_{col.lower()}.png", dpi=130)
    plt.close()

X = df.drop(columns=["customerID", "Churn", "churned", "tenure_group"])
y = df["churned"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42)
numeric = ["tenure", "MonthlyCharges", "TotalCharges"]
categorical = [c for c in X.columns if c not in numeric]
model = make_pipeline(
    make_column_transformer((StandardScaler(), numeric),
                            (OneHotEncoder(handle_unknown="ignore"), categorical)),
    LogisticRegression(max_iter=2000, class_weight="balanced"))
model.fit(X_train, y_train)
print("\n", classification_report(y_test, model.predict(X_test)))
print(f"ROC AUC: {roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]):.3f}")
