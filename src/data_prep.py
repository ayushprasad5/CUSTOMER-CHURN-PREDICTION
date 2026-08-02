"""
Data loading, cleaning, and feature engineering for the Telco Customer Churn project.
"""
import pandas as pd
import numpy as np


def load_raw(path="data/telco.csv"):
    df = pd.read_csv(path)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # TotalCharges has some blank strings for customers with 0 tenure -> coerce to numeric
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"] * df["tenure"])
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    # SeniorCitizen is 0/1 -> make it Yes/No for consistency with other flags
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    # Drop ID column (not predictive, would leak nothing but is useless)
    df = df.drop(columns=["customerID"])

    # Target to binary
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Business-driven feature engineering. These are the features that
    consistently show up as top drivers in churn analyses and give the
    model information it can't easily reconstruct on its own from raw columns.
    """
    df = df.copy()

    # Tenure buckets — churn risk is highly non-linear in tenure
    # (new customers churn a lot, then risk drops sharply)
    df["tenure_bucket"] = pd.cut(
        df["tenure"],
        bins=[-1, 6, 12, 24, 48, 72],
        labels=["0-6mo", "7-12mo", "13-24mo", "25-48mo", "49-72mo"],
    )

    # Count of subscribed add-on services (proxy for "stickiness"/product depth)
    service_cols = [
        "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    df["num_services"] = (df[service_cols] == "Yes").sum(axis=1)

    # Has internet but none of the security/support add-ons -> under-protected, high-risk segment
    no_addon_cols = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"]
    df["no_protection_addons"] = (
        (df["InternetService"] != "No")
        & (df[no_addon_cols] == "No").all(axis=1)
    ).astype(int)

    # Average monthly spend so far vs current monthly charge — a proxy for recent price change
    # (avoid div-by-zero for tenure==0 customers)
    safe_tenure = df["tenure"].replace(0, 1)
    df["avg_monthly_spend"] = df["TotalCharges"] / safe_tenure
    df["charge_increase_ratio"] = df["MonthlyCharges"] / df["avg_monthly_spend"].replace(0, np.nan)
    df["charge_increase_ratio"] = df["charge_increase_ratio"].fillna(1.0)

    # Contract risk flag — month-to-month + electronic check is the classic high-churn combo
    df["high_risk_combo"] = (
        (df["Contract"] == "Month-to-month") & (df["PaymentMethod"] == "Electronic check")
    ).astype(int)

    # Is a new customer (first 3 months are the highest-risk window)
    df["is_new_customer"] = (df["tenure"] <= 3).astype(int)

    return df


def get_feature_lists(df: pd.DataFrame, target="Churn"):
    numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
    if target in numeric_features:
        numeric_features.remove(target)
    categorical_features = df.select_dtypes(include=["object", "category"]).columns.tolist()
    return numeric_features, categorical_features


if __name__ == "__main__":
    df = load_raw()
    df = clean(df)
    df = engineer_features(df)
    print(df.shape)
    print(df.head())
    df.to_csv("data/telco_processed.csv", index=False)
