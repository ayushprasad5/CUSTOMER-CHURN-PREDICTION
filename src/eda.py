"""
Exploratory Data Analysis — generates the key charts used in the README / report.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from data_prep import load_raw, clean, engineer_features

sns.set_theme(style="whitegrid", palette="deep")
OUT = "outputs"


def churn_rate_overall(df):
    rate = df["Churn"].mean() * 100
    fig, ax = plt.subplots(figsize=(5, 5))
    counts = df["Churn"].value_counts().rename({0: "Stayed", 1: "Churned"})
    colors = ["#3B82F6", "#EF4444"]
    ax.pie(counts, labels=counts.index, autopct="%1.1f%%", colors=colors,
           startangle=90, wedgeprops={"edgecolor": "white", "linewidth": 2})
    ax.set_title(f"Overall Churn Rate ({rate:.1f}% churned, n={len(df)})", fontsize=13)
    fig.tight_layout()
    fig.savefig(f"{OUT}/01_overall_churn_rate.png", dpi=150)
    plt.close(fig)
    return rate


def churn_by_contract(df):
    fig, ax = plt.subplots(figsize=(7, 5))
    rates = df.groupby("Contract")["Churn"].mean().sort_values(ascending=False) * 100
    sns.barplot(x=rates.index, y=rates.values, ax=ax, palette="Reds_r")
    ax.set_ylabel("Churn Rate (%)")
    ax.set_xlabel("Contract Type")
    ax.set_title("Churn Rate by Contract Type")
    for i, v in enumerate(rates.values):
        ax.text(i, v + 1, f"{v:.1f}%", ha="center", fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUT}/02_churn_by_contract.png", dpi=150)
    plt.close(fig)


def churn_by_tenure(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(data=df, x="tenure", hue="Churn", multiple="stack",
                 bins=30, palette=["#3B82F6", "#EF4444"], ax=ax)
    ax.set_title("Tenure Distribution: Churned vs Retained")
    ax.set_xlabel("Tenure (months)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/03_churn_by_tenure.png", dpi=150)
    plt.close(fig)


def churn_by_monthly_charges(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.kdeplot(data=df, x="MonthlyCharges", hue="Churn", fill=True,
                palette=["#3B82F6", "#EF4444"], alpha=0.4, ax=ax)
    ax.set_title("Monthly Charges Distribution: Churned vs Retained")
    fig.tight_layout()
    fig.savefig(f"{OUT}/04_churn_by_monthly_charges.png", dpi=150)
    plt.close(fig)


def churn_by_payment_internet(df):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    rates1 = df.groupby("PaymentMethod")["Churn"].mean().sort_values(ascending=False) * 100
    sns.barplot(x=rates1.values, y=rates1.index, ax=axes[0], palette="Reds_r")
    axes[0].set_title("Churn Rate by Payment Method")
    axes[0].set_xlabel("Churn Rate (%)")

    rates2 = df.groupby("InternetService")["Churn"].mean().sort_values(ascending=False) * 100
    sns.barplot(x=rates2.index, y=rates2.values, ax=axes[1], palette="Reds_r")
    axes[1].set_title("Churn Rate by Internet Service")
    axes[1].set_ylabel("Churn Rate (%)")
    for i, v in enumerate(rates2.values):
        axes[1].text(i, v + 1, f"{v:.1f}%", ha="center", fontweight="bold")

    fig.tight_layout()
    fig.savefig(f"{OUT}/05_churn_by_payment_internet.png", dpi=150)
    plt.close(fig)


def correlation_heatmap(df):
    numeric_df = df.select_dtypes(include="number")
    fig, ax = plt.subplots(figsize=(9, 7))
    corr = numeric_df.corr()
    sns.heatmap(corr, annot=False, cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Heatmap (Engineered Features)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/06_correlation_heatmap.png", dpi=150)
    plt.close(fig)


def high_risk_combo_chart(df):
    fig, ax = plt.subplots(figsize=(6, 5))
    rates = df.groupby("high_risk_combo")["Churn"].mean() * 100
    rates.index = ["Other", "Month-to-Month +\nElectronic Check"]
    sns.barplot(x=rates.index, y=rates.values, ax=ax, palette=["#3B82F6", "#EF4444"])
    ax.set_ylabel("Churn Rate (%)")
    ax.set_title("Engineered Feature: High-Risk Combo Segment")
    for i, v in enumerate(rates.values):
        ax.text(i, v + 1, f"{v:.1f}%", ha="center", fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUT}/07_high_risk_combo.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    df = load_raw()
    df = clean(df)
    df = engineer_features(df)

    rate = churn_rate_overall(df)
    churn_by_contract(df)
    churn_by_tenure(df)
    churn_by_monthly_charges(df)
    churn_by_payment_internet(df)
    correlation_heatmap(df)
    high_risk_combo_chart(df)

    print(f"Overall churn rate: {rate:.2f}%")
    print("EDA charts saved to outputs/")
