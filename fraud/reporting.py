"""Out-of-sample evaluation and reproducible figures."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
)

from fraud.data import FEATURES, SEED


def save_figure(fig, destination):
    fig.savefig(destination, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def exploratory(train, destination):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    counts = train.Class.value_counts().sort_index()
    axes[0, 0].bar(["Legitimate", "Fraud"], counts, color=["#336799", "#c15442"])
    axes[0, 0].set_yscale("log")
    axes[0, 0].bar_label(axes[0, 0].containers[0], padding=3)
    axes[0, 0].set_ylim(1, counts.max() * 3)
    axes[0, 0].set(title="Training class balance", ylabel="Transactions (log scale)")
    for label, group in train.groupby("Class"):
        name = "Fraud" if label else "Legitimate"
        color = "#c15442" if label else "#336799"
        axes[0, 1].hist(group.Amount, bins=40, density=True, histtype="step",
                        range=(0, 1000), label=name, color=color)
        axes[1, 0].hist(np.log1p(group.Amount), bins=40, density=True, histtype="step",
                        range=(0, 11), label=name, color=color)
        axes[1, 1].hist(group.Time / 3600, bins=24, density=True, histtype="step",
                        range=(0, 48), label=name, color=color)
    axes[0, 1].set(title="Amount (display clipped to 1,000)", xlabel="Amount", ylabel="Density")
    axes[1, 0].set(title="Log-transformed amount", xlabel="log(1 + Amount)", ylabel="Density")
    axes[1, 1].set(title="Elapsed time by class", xlabel="Elapsed hours", ylabel="Density")
    for axis in (axes[0, 1], *axes[1]):
        axis.legend()
    save_figure(fig, destination / "eda.png")


def evaluation(y, scores, winner, threshold, destination):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    for name, values in scores.items():
        PrecisionRecallDisplay.from_predictions(y, values, name=name, ax=axes[0])
        RocCurveDisplay.from_predictions(y, values, name=name, ax=axes[1])
    axes[0].axhline(y.mean(), color="#777777", linestyle=":", label="Test prevalence")
    axes[1].plot([0, 1], [0, 1], ":", color="#777777")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[1].legend(loc="lower right", fontsize=8)
    axes[0].set_title("Held-out precision–recall")
    axes[1].set_title("Held-out ROC")
    save_figure(fig, destination / "curves.png")
    fig, axis = plt.subplots(figsize=(4.8, 4))
    ConfusionMatrixDisplay.from_predictions(
        y, scores[winner] >= threshold, display_labels=["Legitimate", "Fraud"],
        values_format="d", cmap="Blues", colorbar=False, ax=axis,
    )
    axis.set_title(f"{winner} at threshold {threshold:.4g}")
    save_figure(fig, destination / "confusion.png")


def explain(model, train, validation, destination):
    background = train.sample(24, random_state=SEED)
    sample = validation.sample(180, random_state=SEED)
    featured = validation.loc[validation.Class.eq(1)].sample(1, random_state=SEED)
    frame = sample[FEATURES]

    def score(values):
        import pandas as pd

        return model.predict_proba(pd.DataFrame(values, columns=FEATURES))[:, 1]

    explainer = shap.PermutationExplainer(score, background[FEATURES], seed=SEED)
    kwargs = {"max_evals": 3 * (2 * len(FEATURES) + 1), "silent": True}
    global_values = explainer(frame, **kwargs)
    shap.plots.beeswarm(global_values, max_display=12, show=False)
    save_figure(plt.gcf(), destination / "shap-summary.png")
    individual = explainer(featured[FEATURES], **kwargs)[0]
    shap.plots.waterfall(individual, max_display=12, show=False)
    save_figure(plt.gcf(), destination / "shap-waterfall.png")
    mean_absolute = np.abs(global_values.values).mean(axis=0)
    ranking = sorted(zip(FEATURES, mean_absolute.tolist()), key=lambda pair: -pair[1])
    local = sorted(zip(FEATURES, individual.values.tolist()), key=lambda pair: -abs(pair[1]))
    return {
        "mean_absolute_shap": dict(ranking),
        "example_base": float(individual.base_values),
        "example_score": float(score(featured[FEATURES])[0]),
        "example_contributions": dict(local),
    }


def write_report(report, destination):
    (Path(destination) / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
