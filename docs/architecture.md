# Experiment architecture

```mermaid
flowchart TD
    A[Official benchmark CSV] --> B[Validate schema and audit exact duplicates]
    B --> C[Stratified split]
    C --> T[Training 60%]
    C --> V[Validation 20%]
    C --> H[Held-out test 20%]
    T --> E[Training EDA]
    T --> G[Three-fold grid search by average precision]
    G --> P[Fold-local median imputation, Amount log1p and scaling]
    P --> F[Fit candidates and refit on training]
    F --> S[Select highest mean CV average precision]
    V --> L[Choose threshold from validation scores]
    S --> L
    S --> X[Permutation SHAP with train background and validation examples]
    H --> R[Score frozen candidates and selected policy]
    L --> R
    L --> D[Local artifact and Streamlit simulation]
```

## Data handling

The loader checks the feature and target schema and downloads the CSV to a local cache when absent. It records a SHA-256 digest with the evaluation. Exact duplicate feature signatures are consolidated before splitting so copies cannot land in separate partitions. All rows of a signature with contradictory labels would be excluded. Outcome-aware handling of such conflicts is a benchmark curation choice. Duplicate rows may represent genuine repeat transactions, so the curated prevalence differs from the raw prevalence.

The held-out partition is reserved before training EDA or parameter selection. A second split divides the development data into training and validation. Both calls use stratification and seed 42. The test labels support stratification and the final evaluation. They never fit preprocessing, tune model settings, or choose a threshold. The original PCA transformation was supplied upstream and its fitting protocol is unknown. Customer-level and temporal dependencies remain unmeasured.

## Pipeline and selection

Within each fold, median imputation precedes the Amount log1p transformation and feature standardization. Linear and forest grids compare unweighted and balanced class weights. XGBoost compares unweighted training with a negative-to-positive weight calculated within each fit. There is no synthetic resampling. Random Forest uses a 50% per-tree sample and 48 trees to manage runtime. XGBoost uses CPU histogram training. Two concurrent grid jobs each use one worker thread per tree estimator.

Grid search ranks settings by three-fold mean average precision and refits each candidate on training data. The winner is fixed before validation selects the alert threshold. The hypothetical policy maximizes recall while requiring validation precision of at least 50%. Ties favor higher precision and then a higher threshold. If infeasible, maximum F1 is used with recall and threshold as tie breakers. The score uses an inclusive threshold. Validation also reports fixed cutoffs of 0.5 and 0.3. There is no refit after threshold selection, which preserves the score scale used to select the cutoff.

## Reporting and serving

The terminal and notebook share one experiment function. It writes structured metrics, five figures and a local serialized pipeline with its threshold. The notebook embeds the plots. The Streamlit form loads the locally trained artifact and scores a synthetic example with 30 editable inputs. The artifact is excluded from Git and should be loaded only from a trusted local training run. CI covers linting, dependency consistency and unit tests using synthetic data. The full benchmark is executed separately to avoid downloading the CSV on every push.

The threshold represents review triage. False positives use analyst capacity and affect legitimate transactions if review delays processing. False negatives remain unflagged. The benchmark supplies no review capacity, fraud-loss model or cost model. No financial savings are estimated.
