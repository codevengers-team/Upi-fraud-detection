from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "final_pipeline.joblib"
METADATA_PATH = ROOT / "models" / "metadata.json"

st.set_page_config(
    page_title="UPI Fraud Detection",
    page_icon="🔎",
    layout="wide"
)

st.title("UPI Fraud Detection")
st.caption("Machine-learning prototype for transaction risk assessment.")
st.warning(
    "Predictions are model estimates, not proof of fraud. "
    "Validate inputs and review flagged transactions before taking action."
)

if not MODEL_PATH.exists():
    st.error(
        "Trained model artifact not found. Train the model first using "
        "`python src/train.py --data path/to/data.csv --target fraud`."
    )
    st.stop()

@st.cache_resource
def load_artifact(path: str):
    return joblib.load(path)

artifact = load_artifact(str(MODEL_PATH))
pipeline = artifact["pipeline"]
feature_columns = artifact["feature_columns"]
threshold = float(artifact["threshold"])
selected_model = artifact.get("selected_model", "Unknown model")

with st.sidebar:
    st.header("Model details")
    st.write(f"**Model:** {selected_model}")
    st.write(f"**Fraud threshold:** {threshold:.3f}")
    st.write(f"**Required features:** {len(feature_columns)}")
    st.caption("Input schema is loaded from the saved training artifact.")

overview, single, batch, metrics_tab = st.tabs([
    "Overview", "Single prediction", "Batch CSV", "Evaluation"
])

with overview:
    c1, c2 = st.columns(2)
    c1.metric("Selected model", selected_model)
    c2.metric("Decision threshold", f"{threshold:.3f}")
    st.markdown(
        """
        ### Workflow
        1. Validate transaction fields.
        2. Apply the saved preprocessing and model pipeline.
        3. Estimate fraud probability.
        4. Flag transactions exceeding the validation-selected threshold.
        5. Review results with appropriate human oversight.
        """
    )
    st.info(
        "Manual prediction is available only when the saved artifact's features "
        "can be meaningfully supplied. Features requiring historical transaction "
        "context should come from a trusted upstream feature pipeline."
    )

def validate_input_columns(frame: pd.DataFrame) -> tuple[bool, list[str], list[str]]:
    missing = [c for c in feature_columns if c not in frame.columns]
    extra = [c for c in frame.columns if c not in feature_columns]
    return not missing, missing, extra

def predict_frame(frame: pd.DataFrame) -> pd.DataFrame:
    ok, missing, _ = validate_input_columns(frame)
    if not ok:
        raise ValueError(f"Missing required feature columns: {missing}")
    X = frame.loc[:, feature_columns].copy()
    probs = pipeline.predict_proba(X)[:, 1]
    out = frame.copy()
    out["fraud_probability"] = probs
    out["predicted_fraud"] = (probs >= threshold).astype(int)
    out["prediction_label"] = out["predicted_fraud"].map({
        0: "Not flagged",
        1: "Potential fraud"
    })
    return out

with single:
    st.subheader("Single transaction")
    st.write(
        "Enter the exact required feature names. Categorical values must use "
        "values compatible with the training data. Do not invent values for "
        "historical features."
    )
    with st.form("single_prediction"):
        inputs = {}
        cols = st.columns(2)
        for idx, col_name in enumerate(feature_columns):
            with cols[idx % 2]:
                inputs[col_name] = st.text_input(col_name, key=f"single_{col_name}")
        submitted = st.form_submit_button("Predict")

    if submitted:
        try:
            row = pd.DataFrame([inputs])
            # Keep text values for categorical columns; convert parseable numerics.
            for col in feature_columns:
                try:
                    row[col] = pd.to_numeric(row[col], errors="raise")
                except (ValueError, TypeError):
                    pass
            result = predict_frame(row)
            prob = float(result["fraud_probability"].iloc[0])
            pred = int(result["predicted_fraud"].iloc[0])
            a, b = st.columns(2)
            a.metric("Estimated fraud probability", f"{prob:.2%}")
            b.metric("Model result", "Potential fraud" if pred else "Not flagged")
            if pred:
                st.error("This transaction exceeds the selected fraud threshold.")
            else:
                st.success("This transaction does not exceed the selected threshold.")
            st.dataframe(result, use_container_width=True)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

with batch:
    st.subheader("Batch CSV prediction")
    uploaded = st.file_uploader("Upload CSV with all required feature columns", type=["csv"])
    if uploaded is not None:
        try:
            batch_df = pd.read_csv(uploaded)
            ok, missing, extra = validate_input_columns(batch_df)
            if not ok:
                st.error(f"Missing required columns: {missing}")
            else:
                if extra:
                    st.caption(f"Extra columns ignored for prediction: {extra}")
                if batch_df.empty:
                    st.warning("The uploaded CSV contains no rows.")
                else:
                    result = predict_frame(batch_df)
                    st.dataframe(result.head(100), use_container_width=True)
                    st.download_button(
                        "Download predictions CSV",
                        data=result.to_csv(index=False).encode("utf-8"),
                        file_name="upi_fraud_predictions.csv",
                        mime="text/csv"
                    )
        except Exception as exc:
            st.error(f"Could not process CSV: {exc}")

with metrics_tab:
    st.subheader("Saved evaluation")
    metrics_path = ROOT / "outputs" / "metrics" / "final_test_metrics.json"
    comparison_path = ROOT / "outputs" / "metrics" / "model_comparison.csv"
    if metrics_path.exists():
        with open(metrics_path, encoding="utf-8") as f:
            metrics = json.load(f)
        st.json(metrics)
    else:
        st.info("Final evaluation metrics have not been generated yet.")
    if comparison_path.exists():
        st.markdown("### Validation model comparison")
        st.dataframe(pd.read_csv(comparison_path), use_container_width=True)
    for image_name in ["confusion_matrix.png", "roc_curve.png", "precision_recall_curve.png"]:
        image_path = ROOT / "outputs" / "figures" / image_name
        if image_path.exists():
            st.image(str(image_path), caption=image_name.replace("_", " ").replace(".png", "").title())
