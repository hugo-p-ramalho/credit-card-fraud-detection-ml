"""Interactive scoring with a locally trained pipeline and synthetic input."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from fraud.data import FEATURES


@st.cache_resource
def load_model(path, modified_at):
    """Invalidate the cache when the local training artifact changes."""
    return joblib.load(path)


st.set_page_config(page_title="Fraud screening prototype", layout="centered")
st.title("Fraud screening prototype")
st.caption("Educational use only. Inputs are synthetic. The score is uncalibrated.")
path = Path("artifacts/model.joblib")
if not path.is_file():
    st.info("Run `python -m fraud.run` from the project root to train the local model.")
    st.stop()

artifact = load_model(path, path.stat().st_mtime_ns)
with st.form("transaction"):
    time = st.number_input("Elapsed time (seconds)", min_value=0.0, value=3600.0)
    amount = st.number_input("Transaction amount", min_value=0.0, value=25.0)
    with st.expander("Anonymized PCA components"):
        left, right = st.columns(2)
        components = {
            feature: (left if i % 2 == 0 else right).number_input(feature, value=0.0)
            for i, feature in enumerate(FEATURES[1:-1])
        }
    submitted = st.form_submit_button("Score transaction")

if submitted:
    frame = pd.DataFrame([{"Time": time, "Amount": amount, **components}], columns=FEATURES)
    score = artifact["pipeline"].predict_proba(frame)[0, 1]
    threshold = artifact["threshold"]
    a, b = st.columns(2)
    a.metric("Fraud score", f"{score:.6f}")
    b.metric("Review threshold", f"{threshold:.6f}")
    st.write("Decision: review" if score >= threshold else "Decision: no review")
    st.caption(f"Model: {artifact['name']}")
