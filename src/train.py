"""
Model training pipeline for churn prediction.

Trains two models — Logistic Regression (interpretable baseline) and Random Forest
(final model) — handles class imbalance with SMOTE, tunes a few hyperparameters,
and picks the best model based on ROC-AUC + a business-driven cost analysis for
the decision threshold.
"""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve, f1_score,
    confusion_matrix, classification_report, average_precision_score,
)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

from data_prep import load_raw, clean, engineer_features, get_feature_lists

RANDOM_STATE = 42
OUT = "outputs"
MODELS = "models"


def build_preprocessor(numeric_features, categorical_features):
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), categorical_features),
        ]
    )


def train_all():
    df = load_raw()
    df = clean(df)
    df = engineer_features(df)

    y = df["Churn"]
    X = df.drop(columns=["Churn"])
    numeric_features, categorical_features = get_feature_lists(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    preprocessor = build_preprocessor(numeric_features, categorical_features)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    results = {}
    fitted_models = {}

    # ---------- 1. Logistic Regression (interpretable baseline) ----------
    lr_pipe = ImbPipeline([
        ("prep", preprocessor),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
    ])
    lr_param_grid = {"clf__C": [0.01, 0.1, 0.5, 1, 2, 5]}
    lr_search = RandomizedSearchCV(
        lr_pipe, lr_param_grid, n_iter=6, scoring="roc_auc", cv=cv,
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    lr_search.fit(X_train, y_train)
    fitted_models["Logistic Regression"] = lr_search.best_estimator_

    # ---------- 2. Random Forest ----------
    rf_pipe = ImbPipeline([
        ("prep", preprocessor),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
    ])
    rf_param_grid = {
        "clf__n_estimators": [200, 300],
        "clf__max_depth": [8, 12, None],
        "clf__min_samples_leaf": [1, 2, 4],
    }
    rf_search = RandomizedSearchCV(
        rf_pipe, rf_param_grid, n_iter=8, scoring="roc_auc", cv=cv,
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    rf_search.fit(X_train, y_train)
    fitted_models["Random Forest"] = rf_search.best_estimator_

    # ---------- Evaluate all on the held-out test set ----------
    for name, model in fitted_models.items():
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        results[name] = {
            "roc_auc": roc_auc_score(y_test, proba),
            "pr_auc": average_precision_score(y_test, proba),
            "f1_at_0.5": f1_score(y_test, pred),
        }
        print(f"{name}: {results[name]}")

    best_name = max(results, key=lambda n: results[n]["roc_auc"])
    best_model = fitted_models[best_name]
    print(f"\nBest model by ROC-AUC: {best_name}")

    # ---------- ROC curve comparison plot ----------
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, model in fitted_models.items():
        proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC={results[name]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT}/08_roc_comparison.png", dpi=150)
    plt.close(fig)

    # ---------- Business-driven threshold selection for best model ----------
    # Assume: cost of losing a churned customer we didn't flag (FN) = avg customer LTV
    # cost of a retention offer sent to a customer who wouldn't have churned (FP) = offer cost
    # These are illustrative, documented assumptions — swap in real unit economics.
    avg_monthly_charge = X_test["MonthlyCharges"].mean()
    ltv_months = 12  # assumed remaining lifetime value horizon
    cost_fn = avg_monthly_charge * ltv_months       # revenue lost if churner not caught
    cost_fp = avg_monthly_charge * 3                # cost of a retention discount/incentive

    proba_best = best_model.predict_proba(X_test)[:, 1]
    thresholds = np.linspace(0.01, 0.99, 99)
    costs = []
    for t in thresholds:
        pred_t = (proba_best >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred_t).ravel()
        total_cost = fn * cost_fn + fp * cost_fp
        costs.append(total_cost)
    best_threshold = thresholds[int(np.argmin(costs))]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(thresholds, costs, color="#EF4444")
    ax.axvline(best_threshold, color="black", linestyle="--",
               label=f"Optimal threshold = {best_threshold:.2f}")
    ax.axvline(0.5, color="gray", linestyle=":", label="Default threshold = 0.50")
    ax.set_xlabel("Classification Threshold")
    ax.set_ylabel("Estimated Total Business Cost ($)")
    ax.set_title(f"Cost-Optimized Threshold — {best_name}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT}/09_cost_threshold.png", dpi=150)
    plt.close(fig)

    # ---------- Confusion matrix at both thresholds ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, t, title in zip(
        axes, [0.5, best_threshold], ["Default Threshold (0.50)", f"Cost-Optimized ({best_threshold:.2f})"]
    ):
        pred_t = (proba_best >= t).astype(int)
        cm = confusion_matrix(y_test, pred_t)
        import seaborn as sns
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Stay", "Churn"], yticklabels=["Stay", "Churn"])
        ax.set_title(title)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(f"{OUT}/10_confusion_matrices.png", dpi=150)
    plt.close(fig)

    # ---------- Risk tiers on full customer base (test set) for business use ----------
    risk_df = X_test.copy()
    risk_df["churn_probability"] = proba_best
    risk_df["actual_churn"] = y_test.values
    risk_df["risk_tier"] = pd.cut(
        risk_df["churn_probability"], bins=[0, 0.3, 0.6, 1.0],
        labels=["Low", "Medium", "High"],
    )
    tier_summary = risk_df.groupby("risk_tier", observed=True).agg(
        customers=("churn_probability", "count"),
        avg_predicted_prob=("churn_probability", "mean"),
        actual_churn_rate=("actual_churn", "mean"),
    ).reset_index()
    tier_summary.to_csv(f"{OUT}/risk_tier_summary.csv", index=False)
    print("\nRisk tier summary:")
    print(tier_summary)

    # ---------- Save everything ----------
    joblib.dump(best_model, f"{MODELS}/best_model.pkl")
    joblib.dump(fitted_models, f"{MODELS}/all_models.pkl")

    metadata = {
        "best_model_name": best_name,
        "results": results,
        "cost_optimized_threshold": float(best_threshold),
        "default_threshold": 0.5,
        "assumptions": {
            "avg_monthly_charge": float(avg_monthly_charge),
            "assumed_ltv_months": ltv_months,
            "cost_false_negative": float(cost_fn),
            "cost_false_positive": float(cost_fp),
        },
        "test_set_size": len(X_test),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
    }
    with open(f"{MODELS}/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    # classification report for best model at optimized threshold
    pred_opt = (proba_best >= best_threshold).astype(int)
    report = classification_report(y_test, pred_opt, target_names=["Stay", "Churn"])
    with open(f"{OUT}/classification_report.txt", "w") as f:
        f.write(f"Best model: {best_name}\nThreshold: {best_threshold:.2f}\n\n{report}")
    print(report)

    # Save test set + processed df for the SHAP script / app to reuse
    X_test.to_csv(f"{MODELS}/X_test.csv", index=False)
    y_test.to_csv(f"{MODELS}/y_test.csv", index=False)
    X_train.to_csv(f"{MODELS}/X_train.csv", index=False)

    return best_model, best_name, metadata


if __name__ == "__main__":
    train_all()
