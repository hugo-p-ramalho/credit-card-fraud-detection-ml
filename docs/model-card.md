# Model card

## Model and intended use

Binary supervised classifier for the anonymized credit card fraud benchmark. The intended audience is students, practitioners and recruiters reviewing a reproducible experiment. The example decision flags a transaction for manual review. The educational prototype is unsuitable for real banking decisions, automated declines or claims about customer behavior.

Inputs are relative Time, nonnegative Amount, and 28 anonymized PCA components. The pipeline performs median imputation, applies log1p to Amount and standardizes the 30 transformed features. Output is the model's uncalibrated positive-class score and a review flag based on a validation-selected cutoff.

## Selected model and evaluation

- XGBoost achieved mean three-fold CV AP of 0.8246 with `{"model__balance": false, "model__max_depth": 3}`.
- Training used 170,235 transactions, including 284 frauds.
- Threshold validation used 56,745 transactions, including 94 frauds.
- The selected threshold was `0.0223112646` under the maximum recall at validation precision ≥ 0.50 policy.
- The held-out test contained 56,746 transactions, including 95 frauds.
- The model reached 54.0% precision, 78.9% recall, 0.6410 F1, 0.7901 AP and 0.9669 ROC-AUC.
- The confusion matrix records 56,587 true negatives, 64 false positives, 20 false negatives and 75 true positives.
- `V14`, `V7`, `V15`, `V4`, `V8` had the highest mean absolute SHAP contributions. The analysis uses 180 validation rows against 24 training background rows.

## Limitations

- The source spans roughly two days and lacks account identifiers, merchant attributes and demographic fields. Group independence, cohort fairness, label delays and future-period performance cannot be assessed.
- Stratified row-level sampling estimates performance within this benchmark. Exact duplicate signatures were removed. Real repeat transactions, near duplicates and upstream dependencies can still matter.
- Precision and review volume depend on prevalence and the transaction mix. The validation precision floor is a hypothetical policy. It carries no delivery guarantee.
- The score is uncalibrated. The benchmark provides no actual analyst capacity or costs, so the reported counts are workload proxies.
- SHAP explains model scores using a sampled reference distribution. The features are anonymized, the attributions are approximate, and the results do not establish causality. Marginal perturbations can produce combinations outside the observed feature distribution.
- Synthetic Streamlit inputs may fall outside the model's training distribution.

## Reproducibility and follow-up

Use the [experiment instructions](../README.md#reproduce-locally) and [split and selection protocol](architecture.md). The [machine-readable report](../reports/metrics.json) records data fingerprint, split sizes, searched settings, chosen threshold, test results and SHAP attributions.

Future validation would use longer windows, grouped forward evaluation, uncertainty intervals, calibration on independent labeled data and a prospective review-capacity study.
