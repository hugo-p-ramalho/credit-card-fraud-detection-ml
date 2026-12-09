# LinkedIn post · English

I built an end-to-end credit card fraud detection project in Python, based on a Digital Innovation One challenge. The benchmark has 492 frauds in 284,807 transactions. Predicting every transaction as legitimate gives 99.83% accuracy and detects zero frauds.

I compared Logistic Regression, Random Forest and XGBoost using stratified cross-validation and average precision. I reserved the test set before tuning, kept preprocessing inside the training pipeline, and picked the review threshold on separate validation data.

On the held-out test, XGBoost detected 75 of 95 frauds with 64 false alerts. That is 78.9% recall, 54.0% precision and 0.7901 average precision. The project includes SHAP analysis, the executed notebook, a model card, GitHub Actions and a local Streamlit prototype.

https://github.com/hugo-p-ramalho/credit-card-fraud-detection-ml

#DataScience #MachineLearning #FraudDetection #ExplainableAI
