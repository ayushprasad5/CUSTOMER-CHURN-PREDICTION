"""
Model explainability using SHAP — global feature importance + example local explanations.
This is what turns a "black box" churn score into something a retention team can act on.
"""
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = "models"
OUT = "outputs"


def get_feature_names(preprocessor):
    num_features = preprocessor.transformers_[0][2]
    cat_encoder = preprocessor.transformers_[1][1]
    cat_features = preprocessor.transformers_[1][2]
    cat_names = list(cat_encoder.get_feature_names_out(cat_features))
    return list(num_features) + cat_names


def main():
    model = joblib.load(f"{MODELS}/best_model.pkl")
    X_test = pd.read_csv(f"{MODELS}/X_test.csv")

    preprocessor = model.named_steps["prep"]
    clf = model.named_steps["clf"]

    X_test_transformed = preprocessor.transform(X_test)
    if hasattr(X_test_transformed, "toarray"):
        X_test_transformed = X_test_transformed.toarray()
    feature_names = get_feature_names(preprocessor)

    # Use a sample for speed on tree explainer if needed
    sample_idx = np.random.RandomState(42).choice(
        len(X_test_transformed), size=min(500, len(X_test_transformed)), replace=False
    )
    X_sample = X_test_transformed[sample_idx]

    # Pick the right SHAP explainer for whichever model won (Logistic Regression
    # is linear, Random Forest/XGBoost are tree-based) — keeps this reusable
    # even if the best model changes on a future run.
    model_type = type(clf).__name__
    if model_type in ("RandomForestClassifier", "XGBClassifier", "LGBMClassifier"):
        explainer = shap.TreeExplainer(clf)
        shap_values = explainer.shap_values(X_sample)
        if isinstance(shap_values, list):  # some tree explainers return [class0, class1]
            shap_values = shap_values[1]
    else:
        background = shap.sample(X_test_transformed, 100, random_state=42)
        explainer = shap.LinearExplainer(clf, background)
        shap_values = explainer.shap_values(X_sample)

    # Global summary (beeswarm)
    plt.figure(figsize=(9, 7))
    shap.summary_plot(shap_values, X_sample, feature_names=feature_names, show=False)
    plt.title("SHAP Summary — Global Feature Impact on Churn Prediction")
    plt.tight_layout()
    plt.savefig(f"{OUT}/11_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Mean |SHAP| bar chart (cleaner for a report/README)
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame({
        "feature": feature_names, "mean_abs_shap": mean_abs_shap
    }).sort_values("mean_abs_shap", ascending=False).head(15)

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(importance_df["feature"][::-1], importance_df["mean_abs_shap"][::-1], color="#3B82F6")
    ax.set_xlabel("Mean |SHAP value| (avg. impact on churn probability)")
    ax.set_title("Top 15 Churn Drivers (SHAP)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/12_shap_top_features.png", dpi=150)
    plt.close(fig)

    importance_df.to_csv(f"{OUT}/shap_feature_importance.csv", index=False)
    print("Top churn drivers:")
    print(importance_df.to_string(index=False))

    # Save the explainer + transformed sample for the Streamlit app's local explanations
    joblib.dump(explainer, f"{MODELS}/shap_explainer.pkl")
    joblib.dump(feature_names, f"{MODELS}/feature_names.pkl")

    print("\nSHAP artifacts saved to outputs/ and models/")


if __name__ == "__main__":
    main()
