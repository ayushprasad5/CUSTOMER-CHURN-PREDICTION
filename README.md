# Customer Churn Prediction & Retention Analytics

An end-to-end churn prediction system built on the IBM Telco Customer Churn dataset (7,043 customers) — going beyond a notebook exercise to a **deployable, explainable, business-actionable tool**.

**Live components:** EDA → feature engineering → model comparison (Logistic Regression vs Random Forest) → class-imbalance handling (SMOTE) → SHAP explainability → cost-based decision threshold → interactive Streamlit dashboard with single & batch prediction.

📄 **New to the project?** See [`EXPLAIN_THIS_PROJECT.md`](./EXPLAIN_THIS_PROJECT.md) for a plain-English walkthrough — elevator pitch, deep-dive script, and answers to likely interview questions.

---

## Why this project is structured this way

Most churn portfolio projects stop at "trained a model, got 80% accuracy." That's not what a retention team can act on. This project is built around the three things that separate a data-science exercise from a decision-support tool:

1. **The threshold is chosen by cost, not by default.** A churn dataset is imbalanced (~26.5% churn here), and the standard 0.5 cutoff is arbitrary — it silently assumes a false negative (losing a customer) costs the same as a false positive (an unnecessary retention offer). It rarely does. This project computes the threshold that minimizes total estimated business cost using explicit, documented assumptions (see `models/metadata.json`), and shows how that changes the confusion matrix.
2. **Every prediction is explainable.** SHAP values are computed globally (which features drive churn overall) and locally (why *this* customer scored the way they did) — the dashboard shows both, framed as "why this prediction" with a suggested action, not just a probability.
3. **It's usable, not just accurate.** A Streamlit app lets someone score a single customer interactively, upload a CSV for batch scoring, and see model performance — no notebook required.

---

## Results

Kept deliberately to two models — a linear baseline and a non-linear comparison — rather than a large model zoo. On this dataset the churn signal is mostly linear/monotonic (contract type, tenure), so a third or fourth model would add tuning surface without adding real accuracy.

| Model | ROC-AUC | PR-AUC | F1 (@0.5) |
|---|---|---|---|
| **Logistic Regression (selected)** | **0.845** | 0.657 | 0.624 |
| Random Forest | 0.843 | 0.653 | 0.624 |

The two are statistically tied. When that happens, the simpler and more interpretable model wins — Logistic Regression's coefficients can be explained directly to a non-technical stakeholder, which matters for a retention use case.

**Cost-optimized threshold: 0.36** (vs. the naive default of 0.5), computed by minimizing `FN × avg_customer_LTV + FP × retention_offer_cost` across candidate thresholds (see `outputs/09_cost_threshold.png`). At this threshold:

| | Precision | Recall | F1 |
|---|---|---|---|
| Churn class | 0.45 | **0.89** | 0.60 |

This is a deliberate trade-off: in most subscription businesses, the cost of missing a churner (lost recurring revenue) is far higher than the cost of a retention offer sent to someone who wasn't going to leave. The model is tuned to catch 89% of actual churners, accepting more false positives in exchange.

### Risk tiers (test set, 1,409 customers)

| Tier | Customers | Avg. predicted risk | Actual churn rate |
|---|---|---|---|
| Low | 607 | 13.4% | 4.8% |
| Medium | 342 | 44.7% | 25.4% |
| High | 460 | 77.7% | 56.1% |

The tiers are well-calibrated — actual churn rate climbs monotonically with predicted risk, which is what makes the score usable for prioritizing a retention team's limited outreach capacity.

### Top churn drivers (SHAP)

1. **Low tenure** — the single strongest driver
2. **Month-to-month contract**
3. **Average monthly spend**
4. **Two-year contract** (protective — reduces churn risk)
5. **Being a new customer** (first 3 months)
6. **Monthly charges**
7. **Paperless billing**
8. **Fiber optic internet**

These line up with the classic industry finding that new, contractually-unlocked customers are the dominant churn segment — see `outputs/11_shap_summary.png` and `outputs/12_shap_top_features.png`.

---

## Project structure

```
churn_project/
├── data/
│   └── telco.csv                  # raw IBM Telco Customer Churn dataset
├── src/
│   ├── data_prep.py                # cleaning + feature engineering
│   ├── eda.py                      # exploratory analysis charts
│   ├── train.py                    # model training, tuning, cost-based threshold
│   └── explain.py                  # SHAP global + local explainability
├── app/
│   └── app.py                      # Streamlit dashboard (predict / insights / batch)
├── models/                         # saved model, explainer, metadata (generated)
├── outputs/                        # all charts + reports (generated)
├── requirements.txt
└── README.md
```

## How to run it

```bash
pip install -r requirements.txt

# 1. Clean data + engineer features
python src/data_prep.py

# 2. Generate EDA charts
python src/eda.py

# 3. Train & tune all models, pick the best, compute cost-optimal threshold
python src/train.py

# 4. Compute SHAP explanations
python src/explain.py

# 5. Launch the dashboard
streamlit run app/app.py
```

## Methodology notes

- **Feature engineering:** beyond the raw columns, added tenure buckets, a service-count "stickiness" score, a "no protection add-ons" flag, an average-monthly-spend-vs-current-charge ratio, and a `high_risk_combo` flag for the classic month-to-month + electronic-check segment. These consistently ranked in the top 15 SHAP features.
- **Class imbalance:** handled with SMOTE inside the training pipeline (fit only on training folds, never on the test set, to avoid leakage).
- **Model selection:** a small hyperparameter search with 5-fold stratified CV, optimizing ROC-AUC, across Logistic Regression and Random Forest — two models chosen deliberately, not a large sweep.
- **Threshold selection:** a documented, swappable cost model (`avg_monthly_charge × assumed LTV months` for a missed churner vs. `avg_monthly_charge × 3` for a retention offer) rather than the default 0.5 cutoff — this assumption lives in one place (`train.py`) and should be replaced with real unit economics in a production setting.
- **Explainability:** SHAP (LinearExplainer for the selected Logistic Regression model; the code also supports TreeExplainer if a tree-based model wins on a future run), both for global driver ranking and per-customer local explanations surfaced in the app.

## Dataset

[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) — 7,043 customers, 21 raw features (demographics, subscribed services, contract/billing details), binary churn label. Overall churn rate: 26.5%.

## Tech stack

Python · pandas · scikit-learn · imbalanced-learn (SMOTE) · SHAP · Streamlit · matplotlib/seaborn

---

*Built by Ayush Prasad*
