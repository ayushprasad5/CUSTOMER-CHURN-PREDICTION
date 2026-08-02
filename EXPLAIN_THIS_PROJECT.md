# How to Explain This Project

## 30-second version (elevator pitch)

"I built a customer churn prediction system using the Telco Customer Churn dataset — about 7,000 customers, 26% of whom churned. I cleaned the data, engineered a few features like tenure buckets and a 'high-risk' flag for month-to-month customers paying by electronic check, then trained a Logistic Regression and a Random Forest and compared them. Logistic Regression actually won — simpler model, same accuracy, and it's directly interpretable. Instead of using the default 50% cutoff to decide who's 'at risk,' I calculated the threshold that minimizes actual business cost — since losing a customer is more expensive than sending an unnecessary retention offer. I used SHAP to explain which factors drive each prediction, and built a Streamlit app where you enter a customer's details and get a churn probability plus the reasons why."

## If they ask "walk me through it in more detail"

**1. The problem.** Telecom companies lose customers every month. If you can flag who's likely to leave *before* they leave, you can send them a retention offer. The dataset has demographics, subscribed services, contract type, and billing info for each customer, with a Yes/No churn label.

**2. Data prep.** A few real-world data issues: `TotalCharges` was stored as text and had blanks for brand-new customers — I converted it to numeric and filled blanks with `tenure × MonthlyCharges`. Nothing exotic, just standard cleaning.

**3. Feature engineering — this is where I added value beyond the raw columns.** Three features I'm most likely to be asked about:
   - `tenure_bucket` — churn risk isn't linear with tenure, it's front-loaded (new customers churn a lot, then it drops off), so bucketing it helps a linear model like Logistic Regression capture that.
   - `num_services` — how many add-on services a customer has. More services = more "sticky" = less likely to leave.
   - `high_risk_combo` — a flag for the specific combination of month-to-month contract + electronic check payment, which the EDA showed was the single highest-risk segment.

**4. Modeling.** Two models, not five — Logistic Regression as an interpretable baseline, Random Forest as a non-linear comparison. I used SMOTE (synthetic oversampling) during training only, because only 26% of customers churn and a model trained on that imbalance just predicts "no churn" for everyone. I tuned a few hyperparameters with cross-validation and compared them on ROC-AUC. Logistic Regression won (0.845 vs 0.843) — close enough that the simpler, more interpretable model was the right pick.

**5. The threshold decision — this is the part that shows business thinking, not just ML.** By default, classifiers use a 50% cutoff: if predicted probability ≥ 0.5, call it "churn." But that assumes a false negative (missing a real churner) costs the same as a false positive (flagging someone who wasn't leaving). It doesn't — losing a customer costs a lot more than the cost of a retention offer. So I computed, for a range of thresholds, `(missed churners × cost of losing a customer) + (false alarms × cost of a retention offer)`, and picked the threshold that minimizes that total cost. That came out to 0.36, not 0.5. At that threshold the model catches about 89% of actual churners.

**6. Explainability.** I used SHAP to answer "why did the model say this customer is at risk?" — both overall (which features matter most across all customers) and per-customer (why *this* person scored high). The top drivers — tenure, contract type, monthly charges — match what you'd expect from the EDA, which is a good sanity check that the model learned something real.

**7. The app.** A Streamlit dashboard where you can enter a customer's details and get a probability, a risk tier, and the top SHAP reasons — plus a suggested action (priority outreach / monitor / no action needed).

## Likely follow-up questions

**"Why Logistic Regression over Random Forest if RF is usually better?"**
On this dataset they're statistically tied (0.845 vs 0.843 AUC). When two models perform the same, the simpler and more interpretable one wins — you can literally read the coefficients to explain a prediction to a non-technical stakeholder, which matters a lot for a retention/business use case.

**"Why not just use accuracy as your metric?"**
Because the classes are imbalanced (74% stay, 26% churn) — a model that predicts "everyone stays" gets 74% accuracy while being useless. I used ROC-AUC (ranking quality) and looked at precision/recall for the churn class specifically.

**"How did you validate the model isn't overfitting?"**
5-fold cross-validation during training, and all reported numbers are on a held-out 20% test set the model never saw during training or tuning.

**"What would you do differently in production?"**
The cost assumptions (customer lifetime value, retention offer cost) are illustrative — in production I'd get real numbers from finance/marketing. I'd also retrain periodically as customer behavior shifts, and I'd want to A/B test the retention offers themselves, not just the targeting.

## One-line summary if you only have 10 seconds

"I predicted telecom customer churn with 84.5% ROC-AUC, engineered features around contract risk and tenure, picked a business-cost-optimized decision threshold instead of the default 50%, and explained every prediction with SHAP in a Streamlit app."
