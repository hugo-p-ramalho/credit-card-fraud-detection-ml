"""Training and evaluation entry point used by the CLI and notebook."""
import argparse
import hashlib
import os
from pathlib import Path

import joblib

from fraud.data import TARGET, load_data, prepare, xy
from fraud.modeling import choose_threshold, metrics, train_candidates
from fraud.reporting import evaluation, explain, exploratory, write_report


def run(data_path="data/creditcard.csv", reports_path="reports", model_path="artifacts/model.joblib",
        jobs=2):
    reports = Path(reports_path)
    reports.mkdir(parents=True, exist_ok=True)
    (train, validation, test), audit = prepare(load_data(data_path))
    with Path(data_path).open("rb") as source:
        audit["sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
    audit["majority_accuracy_raw"] = 1 - audit["frauds"] / audit["rows"]
    exploratory(train, reports)

    searches = train_candidates(*xy(train), jobs=jobs)
    winner = max(searches, key=lambda name: searches[name].best_score_)
    model = searches[winner].best_estimator_
    X_val, y_val = xy(validation)
    val_scores = model.predict_proba(X_val)[:, 1]
    threshold, rule = choose_threshold(y_val, val_scores)
    val_comparison = {
        name: metrics(y_val, val_scores, value)
        for name, value in [("default", 0.5), ("lower", 0.3), ("selected", threshold)]
    }

    print(f"Locked {winner} at {threshold:.8g}. Evaluating test.", flush=True)
    X_test, y_test = xy(test)
    test_scores = {
        name: search.predict_proba(X_test)[:, 1] for name, search in searches.items()
    }
    comparison = {
        name: {
            "cv_average_precision": float(search.best_score_),
            "cv_std": float(search.cv_results_["std_test_score"][search.best_index_]),
            "best_params": search.best_params_,
            "cv_trials": [
                {"params": params, "average_precision": float(mean), "std": float(std)}
                for params, mean, std in zip(
                    search.cv_results_["params"], search.cv_results_["mean_test_score"],
                    search.cv_results_["std_test_score"],
                )
            ],
            "test_at_0_5": metrics(y_test, test_scores[name], 0.5),
        }
        for name, search in searches.items()
    }
    evaluation(y_test, test_scores, winner, threshold, reports)
    report = {
        "audit": audit,
        "splits": {
            name: {"rows": len(part), "frauds": int(part[TARGET].sum())}
            for name, part in [("train", train), ("validation", validation), ("test", test)]
        },
        "training_summary": {
            "amount_quantiles_by_class": {
                str(int(label)): {
                    str(quantile): float(value)
                    for quantile, value in group["Amount"].quantile([0, 0.5, 0.95, 1]).items()
                }
                for label, group in train.groupby(TARGET)
            },
            "time_hours": {
                "min": float(train["Time"].min() / 3600),
                "max": float(train["Time"].max() / 3600),
            },
        },
        "winner": winner,
        "threshold_rule": rule,
        "validation_thresholds": val_comparison,
        "models": comparison,
        "test_selected": metrics(y_test, test_scores[winner], threshold),
        "shap": explain(model, train, validation, reports),
    }
    write_report(report, reports)
    artifact = Path(model_path)
    artifact.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": model, "threshold": threshold, "name": winner}, artifact)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/creditcard.csv")
    parser.add_argument("--reports", default="reports")
    parser.add_argument("--model", default="artifacts/model.joblib")
    parser.add_argument("--jobs", default=2, type=int)
    args = parser.parse_args()
    os.environ.setdefault("NUMEXPR_MAX_THREADS", "2")
    run(args.data, args.reports, args.model, args.jobs)


if __name__ == "__main__":
    main()
