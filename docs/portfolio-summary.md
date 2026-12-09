# Portfolio summary

**Hugo P. Ramalho · Credit Card Fraud Detection**

A Python data science project that turns transaction scores into a review policy. The workflow assesses data quality, compares supervised classifiers under extreme class imbalance, and reports operational trade-offs on a held-out set.

- **Data science** — Exploratory data analysis, exact duplicate investigation, feature engineering with log1p, and interpretation of anonymized PCA inputs.
- **Machine learning** — scikit-learn pipelines, fold-local class weighting, XGBoost, hyperparameter tuning, average precision and threshold selection.
- **Explainable AI** — SHAP overview and a case-level waterfall in score units.
- **Engineering** — Shared notebook and CLI, pinned direct dependencies, model card, GitHub Actions, unit tests and a Streamlit scoring prototype.

Repository: https://github.com/hugo-p-ramalho/credit-card-fraud-detection-ml

**Held-out results** · XGBoost reached 78.9% recall, 54.0% precision
and 0.7901 average precision. The validation-selected cutoff flagged 75 of
95 test frauds with 64 false alerts.
