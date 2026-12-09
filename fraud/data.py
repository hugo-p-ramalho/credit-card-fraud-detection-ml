"""Load and split the official benchmark."""
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
SEED = 42
FEATURES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
TARGET = "Class"


def load_data(path="data/creditcard.csv"):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".download")
        try:
            urlretrieve(URL, temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    frame = pd.read_csv(path)
    if set(frame.columns) != {*FEATURES, TARGET}:
        raise ValueError("Unexpected dataset schema")
    if not all(pd.api.types.is_numeric_dtype(frame[c]) for c in frame):
        raise ValueError("Expected numeric columns")
    if set(frame[TARGET].unique()) != {0, 1}:
        raise ValueError("Expected both binary labels and no missing labels")
    if np.isinf(frame[FEATURES]).any().any() or frame["Amount"].lt(0).any():
        raise ValueError("Expected finite features and nonnegative Amount")
    return frame[FEATURES + [TARGET]]


def prepare(frame):
    # Exclude ambiguous feature signatures, then keep one row per exact duplicate.
    conflicting = frame.groupby(FEATURES, dropna=False)[TARGET].transform("nunique").gt(1)
    clean = frame.loc[~conflicting].drop_duplicates(subset=FEATURES)
    audit = {
        "rows": len(frame),
        "frauds": int(frame[TARGET].sum()),
        "columns": len(frame.columns),
        "types": {c: str(t) for c, t in frame.dtypes.items()},
        "missing": {c: int(n) for c, n in frame.isna().sum().items()},
        "duplicate_rows": int(frame.duplicated().sum()),
        "conflicting_rows": int(conflicting.sum()),
        "clean_rows": len(clean),
        "clean_frauds": int(clean[TARGET].sum()),
    }
    development, test = train_test_split(
        clean, test_size=0.2, stratify=clean[TARGET], random_state=SEED
    )
    train, validation = train_test_split(
        development, test_size=0.25, stratify=development[TARGET], random_state=SEED
    )
    return (train, validation, test), audit


def xy(frame):
    return frame[FEATURES], frame[TARGET]
