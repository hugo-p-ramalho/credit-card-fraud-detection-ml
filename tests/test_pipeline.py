import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.dummy import DummyClassifier

from fraud.data import FEATURES, SEED, load_data, prepare, xy
from fraud.modeling import WeightedXGBClassifier, choose_threshold, metrics, pipeline


@pytest.fixture
def transactions():
    rng = np.random.default_rng(SEED)
    frame = pd.DataFrame(rng.normal(size=(100, len(FEATURES))), columns=FEATURES)
    frame["Amount"] = frame["Amount"].abs()
    frame["Class"] = np.tile([0, 0, 0, 0, 1], 20)
    return frame


def test_split_excludes_duplicate_and_conflicting_signatures(transactions):
    conflict = transactions.iloc[[1]].assign(Class=1)
    raw = pd.concat([transactions, transactions.iloc[[0]], conflict], ignore_index=True)
    splits, audit = prepare(raw)
    assert audit["duplicate_rows"] == 1
    assert audit["conflicting_rows"] == 2
    assert [len(part) for part in splits] == [59, 20, 20]
    joined = pd.concat(splits)
    assert len(joined) == joined[FEATURES].drop_duplicates().shape[0] == 99
    for part in splits:
        assert part.Class.mean() == pytest.approx(0.2, abs=0.02)
    assert all(a.index.equals(b.index) for a, b in zip(splits, prepare(raw)[0]))


def test_pipeline_imputes_scales_and_transforms_training_amount(transactions):
    train = transactions.copy()
    train.loc[0, "Amount"] = np.nan
    X, y = xy(train)
    model = pipeline(DummyClassifier(strategy="most_frequent")).fit(X, y)
    imputed = X.Amount.fillna(X.Amount.median())
    assert model.named_steps["scale"].mean_[-1] == pytest.approx(np.log1p(imputed).mean())
    assert model.predict_proba(X.iloc[[0]])[0, 1] == 0


def test_xgboost_computes_weight_on_fit(transactions):
    X, y = xy(transactions)
    model = clone(WeightedXGBClassifier(balance=True, n_estimators=2, n_jobs=1))
    model.fit(X, y)
    assert model.get_xgb_params()["scale_pos_weight"] == 4
    model.set_params(balance=False).fit(X, y)
    assert model.get_xgb_params()["scale_pos_weight"] == 1


def test_threshold_maximizes_recall_at_precision_floor():
    y = np.array([1, 0, 1, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.3, 0.3, 0.3])
    threshold, _ = choose_threshold(y, scores)
    assert threshold == 0.7
    result = metrics(y, scores, threshold)
    assert (result["tp"], result["fp"], result["fn"]) == (2, 1, 0)
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["alerts_per_1000"] == 500


def test_threshold_falls_back_to_f1_if_precision_infeasible():
    threshold, rule = choose_threshold(np.array([0, 0, 1]), np.array([0.9, 0.8, 0.2]))
    assert threshold == 0.2
    assert "infeasible" in rule


def test_loader_rejects_invalid_schema(tmp_path, transactions):
    path = tmp_path / "creditcard.csv"
    transactions.drop(columns="V1").to_csv(path, index=False)
    with pytest.raises(ValueError, match="schema"):
        load_data(path)
