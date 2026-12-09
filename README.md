# Credit Card Fraud Detection with Machine Learning

A reproducible Python project for ranking credit card transactions for fraud review. The experiment compares supervised classifiers under extreme class imbalance, translates their scores into an alert policy, and explains the selected model with SHAP. It extends an educational challenge from Digital Innovation One (DIO).

## Business problem and dataset

Reviewing every transaction is impractical. A useful review policy must catch fraud while keeping false alerts within the team's capacity. This benchmark contains 284,807 transactions and 492 frauds (0.173%). Predicting “legitimate” for every row produces **99.83% accuracy and 0% fraud recall** on the raw dataset.

The [official CSV](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv) is hosted by TensorFlow. The 30 inputs are elapsed `Time`, transaction `Amount`, and PCA components `V1` through `V28`. The binary target is `Class`. Individual PCA components have no disclosed business meaning. The code downloads the CSV into the ignored `data/` directory.

## Method

1. Validate the schema, audit missing values and remove exact duplicate feature signatures before splitting. Reserve a stratified 20% test set. Split the remaining data into 60% training and 20% threshold validation.
2. Explore class balance, amount and elapsed time using training rows. Within each training fold, impute medians, transform Amount with NumPy `log1p`, and scale using scikit-learn's `StandardScaler`.
3. Use three-fold stratified grid search to compare Logistic Regression, Random Forest and XGBoost against a DummyClassifier. Compare weighted and unweighted settings. XGBoost computes `scale_pos_weight` from each fit's labels. Rank candidates by mean cross-validation average precision (AP).
4. Freeze the winner and use validation to maximize fraud recall at a hypothetical precision floor of 50%, with a maximum-F1 fallback. Compare cutoffs of 0.5, 0.3 and the selected value. Keep the model weights fixed.
5. Evaluate on held-out data with precision, recall, F1, ROC-AUC, AP and a confusion matrix. Use permutation SHAP to explain the complete scoring pipeline.

![Training class balance and distributions of Amount and Time](reports/eda.png)

The [architecture and methodology](docs/architecture.md) includes the pipeline diagram and leakage controls. See the [executed notebook](notebooks/fraud_detection.ipynb) for the data audit, tables and plots.

## Model comparison

The CSV had 0 missing values and 1,081 exact duplicate rows.
After curation, 473 of 283,726 transactions were positive.
Training contained 284 frauds, validation 94 and
test 95. The candidates below are ordered by training CV AP.
Test threshold metrics in this table use 0.5.

| Model | CV AP mean ± SD | Test AP | Test ROC-AUC | Precision | Recall | F1 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | 0.8246 ± 0.0708 | 0.7901 | 0.9669 | 95.8% | 71.6% | 0.8193 | 3 | 27 |
| Random Forest | 0.8198 ± 0.0594 | 0.7755 | 0.9526 | 95.7% | 69.5% | 0.8049 | 3 | 29 |
| Logistic Regression | 0.7352 ± 0.0377 | 0.6956 | 0.9518 | 85.9% | 57.9% | 0.6918 | 9 | 40 |
| Dummy | 0.0017 ± 0.0000 | 0.0017 | 0.5000 | 0.0% | 0.0% | 0.0000 | 0 | 95 |

**Selected model** · XGBoost, with mean CV AP of 0.8246.
See the [structured report](reports/metrics.json) for all grid trials and confusion counts.

![Held-out precision–recall and ROC curves](reports/curves.png)

## Threshold selection and final test

| Validation policy | Threshold | Precision | Recall | F1 | False positives | False negatives |
|---|---:|---:|---:|---:|---:|---:|
| Default | 0.500000 | 94.9% | 79.8% | 0.8671 | 4 | 19 |
| Lower | 0.300000 | 91.7% | 81.9% | 0.8652 | 7 | 17 |
| Selected | 0.022311 | 53.6% | 86.2% | 0.6612 | 70 | 13 |

At **0.022311**, the frozen XGBoost flagged **75 of 95 frauds**
in the 56,746-transaction test set. It achieved **78.9% recall**,
**54.0% precision**, **0.6410 F1**, **0.7901 AP**
and **0.9669 ROC-AUC**. There were **64 false alerts** and **20 missed frauds**
(2.45 review alerts per 1,000 benchmark transactions).
The predeclared 0.5 comparison caught 68 frauds with 3 false alerts.
At the selected threshold this test therefore had 7 additional fraud detections
and 61 additional false alerts. Under changing prevalence, review volume and precision can shift.

![Held-out confusion matrix at the validation-selected threshold](reports/confusion.png)

## Explainable AI with SHAP

The largest mean absolute attributions in the reproducible SHAP sample were `V14`, `V7`, `V15`, `V4`, `V8`.
In the displayed validation fraud case, the score was 0.9998, starting from
a background mean of 0.0000. The largest local contributions were `V14` (+0.5763), `V7` (+0.1462), `V12` (+0.0907).
The signed values show how inputs move the model score for this case.
Attributions depend on the background and can shift with correlated inputs. The PCA components have no disclosed business interpretation.

![Global permutation SHAP summary](reports/shap-summary.png)

![SHAP waterfall for a validation fraud](reports/shap-waterfall.png)

## Limitations and next experiments

This short anonymized benchmark lacks account, merchant, calendar and review-cost data. The random split
cannot establish future-period or customer-level generalization. The score is uncalibrated.
A longer dataset would support forward validation, separated calibration, drift analysis and
threshold selection informed by review capacity.

## Reproduce locally

Tested with Python 3.12 on Linux. The full benchmark runs on CPU. The first run downloads a roughly 144 MiB CSV. Allow several minutes and disk space for the dependency wheels.

```bash
git clone https://github.com/hugo-p-ramalho/credit-card-fraud-detection-ml.git
cd credit-card-fraud-detection-ml
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
ruff check .
pytest -q
python -m fraud.run
```

Use `--jobs 1` on memory-constrained hosts. Execute and save the notebook in the same environment.

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 notebooks/fraud_detection.ipynb
```

Use `streamlit run app.py` after training to open the educational scoring prototype. It starts with synthetic input, shows the selected threshold and lets visitors adjust Amount, Time and the PCA components.

## Run on Google Colab

Open a CPU runtime and execute the cell below. Afterwards, run `!python -m fraud.run --jobs 1` or open and run the notebook cells in the cloned repository. The tested local Python version is 3.12.

```python
!git clone https://github.com/hugo-p-ramalho/credit-card-fraud-detection-ml.git
%cd credit-card-fraud-detection-ml
%pip install -r requirements.txt
```

## Repository map

| Path | Contents |
|---|---|
| [notebooks/](notebooks/) | Executed Jupyter analysis |
| [fraud/](fraud/) | Data validation, training, evaluation and reporting |
| [reports/](reports/) | Reproduced figures and structured metrics |
| [docs/](docs/) | Architecture, model card and portfolio materials |
| [tests/](tests/) | Automated tests with synthetic fixtures |
| [app.py](app.py) | Local Streamlit simulation |
| [CI workflow](.github/workflows/ci.yml) | Dependency checks, linting and tests |

The [model card](docs/model-card.md) describes scope, limitations and the selected operating point. The [MIT license](LICENSE) covers original code. The benchmark retains its source terms.

## Resumo em português

Projeto de portfólio de detecção de fraudes em transações de cartão de crédito, baseado em um desafio da DIO. A análise explora dados desbalanceados, compara modelos com validação cruzada e escolhe um limiar de revisão em dados de validação. O desempenho é medido em teste reservado e interpretado com SHAP. O repositório inclui notebook executado, testes e um protótipo em Streamlit.

**Author** · [Hugo P. Ramalho](https://github.com/hugo-p-ramalho)
