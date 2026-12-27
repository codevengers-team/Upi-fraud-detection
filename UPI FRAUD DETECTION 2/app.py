"""UPI Fraud Detection — Streamlit Dashboard.

Launch:  streamlit run app.py
"""
from __future__ import annotations

import json
from datetime import date, time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ── paths ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
HANDOFF = ROOT / "upi_fraud_antigravity_handoff"
MODEL_PATH = HANDOFF / "models" / "final_pipeline.joblib"
METADATA_PATH = HANDOFF / "models" / "metadata.json"
METRICS_PATH = HANDOFF / "outputs" / "metrics" / "final_test_metrics.json"
COMPARISON_PATH = HANDOFF / "outputs" / "metrics" / "model_comparison.csv"
FIGURE_DIR = HANDOFF / "outputs" / "figures"

# ── page config ──────────────────────────────────────────────────────────
st.set_page_config(page_title="UPI Fraud Detection", page_icon="🔍", layout="wide")

st.title("🔍 UPI Fraud Detection Dashboard")
st.caption("Machine-learning prototype for transaction risk assessment.")
st.warning(
    "⚠️ Predictions are model estimates, not proof of fraud. "
    "This dataset is synthetic — do not use for real-world decisions without revalidation."
)

# ── load model ───────────────────────────────────────────────────────────
if not MODEL_PATH.exists():
    st.error(
        "Trained model not found. Run:\n"
        "`python upi_fraud_antigravity_handoff/src/train.py "
        "--data fraud_detection_data_100000.csv --target fraud`"
    )
    st.stop()


@st.cache_resource
def load_artifact():
    return joblib.load(str(MODEL_PATH))


artifact = load_artifact()
pipeline = artifact["pipeline"]
feature_columns: list[str] = artifact["feature_columns"]
default_threshold: float = float(artifact["threshold"])
selected_model: str = artifact.get("selected_model", "Unknown")

# ── known categorical values (from training data) ───────────────────────
CATEGORICAL_OPTIONS = {
    "Transaction_Type": [
        "Purchase", "Subscription", "Refund", "Bill Payment",
        "Bank Transfer", "Other", "Investment",
    ],
    "Payment_Gateway": [
        "UPI Pay", "Alpha Bank", "Gamma Bank", "Sigma Bank",
        "CReditPAY", "Dummy Bank", "SamplePay", "Bank of Data", "Other",
    ],
    "Device_OS": ["Android", "iOS", "Windows", "MacOS"],
    "Merchant_Category": [
        "Bill Payment", "Home delivery", "Purchases", "Travel bookings",
        "Utilities", "Investment", "Financial services and Taxes",
        "Brand Vouchers and OTT", "Other", "Donations and Devotion",
        "More Services",
    ],
    "Transaction_Channel": ["Online", "In-store", "Mobile"],
}

# ── sidebar ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Model Details")
    st.write(f"**Model:** {selected_model}")
    st.write(f"**Default threshold:** {default_threshold:.3f}")
    st.write(f"**Feature count:** {len(feature_columns)}")
    threshold = st.slider(
        "Adjust decision threshold",
        min_value=0.05, max_value=0.95,
        value=default_threshold, step=0.025,
        help="Probability ≥ threshold → flagged as fraud.",
    )
    st.caption("Lower threshold → higher recall (catches more fraud) but lower precision.")

# ── helpers ──────────────────────────────────────────────────────────────

def derive_datetime_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive calendar/time features from raw Date and Time columns."""
    out = df.copy()
    if "Date" in out.columns:
        dt = pd.to_datetime(out["Date"], errors="coerce")
        out["Transaction_Year"] = dt.dt.year
        out["Transaction_Month"] = dt.dt.month
        out["Transaction_Day"] = dt.dt.day
        out["Transaction_DayOfWeek"] = dt.dt.dayofweek
        out["Is_Weekend"] = dt.dt.dayofweek.ge(5).astype(float)
        out = out.drop(columns=["Date"])
    if "Time" in out.columns:
        tm = pd.to_datetime(out["Time"].astype(str), format="%H:%M:%S", errors="coerce")
        out["Transaction_Hour"] = tm.dt.hour
        out["Transaction_Minute"] = tm.dt.minute
        out = out.drop(columns=["Time"])
    return out


def validate_columns(df: pd.DataFrame):
    missing = [c for c in feature_columns if c not in df.columns]
    extra = [c for c in df.columns if c not in feature_columns]
    return missing, extra


def predict_frame(df: pd.DataFrame, thresh: float) -> pd.DataFrame:
    missing, _ = validate_columns(df)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    X = df[feature_columns].copy()
    probs = pipeline.predict_proba(X)[:, 1]
    out = df.copy()
    out["fraud_probability"] = probs
    out["predicted_fraud"] = (probs >= thresh).astype(int)
    out["label"] = out["predicted_fraud"].map({0: "✅ Not flagged", 1: "🚨 Potential fraud"})
    return out


# ── tabs ─────────────────────────────────────────────────────────────────
tab_overview, tab_single, tab_batch, tab_eval, tab_about = st.tabs(
    ["📊 Overview", "🔎 Single Prediction", "📁 Batch CSV", "📈 Evaluation", "ℹ️ About"]
)

# ── overview ─────────────────────────────────────────────────────────────
with tab_overview:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selected Model", selected_model)
    c2.metric("Decision Threshold", f"{threshold:.3f}")
    c3.metric("Features", len(feature_columns))
    if METRICS_PATH.exists():
        with open(METRICS_PATH, encoding="utf-8") as f:
            tm = json.load(f)
        c4.metric("Test ROC-AUC", f"{tm['test_roc_auc']:.4f}")
        st.divider()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test Accuracy", f"{tm['test_accuracy']:.2%}")
        m2.metric("Fraud Precision", f"{tm['test_precision_fraud']:.2%}")
        m3.metric("Fraud Recall", f"{tm['test_recall_fraud']:.2%}")
        m4.metric("Fraud F1", f"{tm['test_f1_fraud']:.4f}")

    st.markdown("""
### Workflow
1. Validate transaction fields against the trained feature schema.
2. Derive calendar/time features from raw Date and Time.
3. Apply the saved sklearn preprocessing pipeline.
4. Estimate fraud probability via the trained model.
5. Flag transactions exceeding the threshold.
6. **Review flagged transactions with human oversight.**
    """)
    st.info(
        "Features like `Transaction_Frequency`, `Transaction_Amount_Deviation`, and "
        "`Days_Since_Last_Transaction` require upstream historical computation. "
        "Supply realistic values from a trusted feature pipeline."
    )

# ── single prediction ───────────────────────────────────────────────────
with tab_single:
    st.subheader("Single Transaction Prediction")
    st.write("Enter transaction details below. Date and Time are used to derive calendar features automatically.")

    with st.form("single_form"):
        st.markdown("##### Transaction Details")
        row1 = st.columns(3)
        with row1[0]:
            txn_date = st.date_input("Transaction Date", value=date(2024, 1, 15))
        with row1[1]:
            txn_time = st.time_input("Transaction Time", value=time(14, 30))
        with row1[2]:
            amount_val = st.number_input("Amount (₹)", min_value=0.0, max_value=10000.0, value=500.0, step=10.0)

        st.markdown("##### Category & Channel")
        row2 = st.columns(3)
        with row2[0]:
            txn_type = st.selectbox("Transaction Type", CATEGORICAL_OPTIONS["Transaction_Type"])
        with row2[1]:
            merchant_cat = st.selectbox("Merchant Category", CATEGORICAL_OPTIONS["Merchant_Category"])
        with row2[2]:
            txn_channel = st.selectbox("Transaction Channel", CATEGORICAL_OPTIONS["Transaction_Channel"])

        st.markdown("##### Gateway & Device")
        row3 = st.columns(3)
        with row3[0]:
            gateway = st.selectbox("Payment Gateway", CATEGORICAL_OPTIONS["Payment_Gateway"])
        with row3[1]:
            device_os = st.selectbox("Device OS", CATEGORICAL_OPTIONS["Device_OS"])
        with row3[2]:
            txn_city = st.text_input("Transaction City", value="Mumbai")

        row3b = st.columns(2)
        with row3b[0]:
            txn_state = st.text_input("Transaction State", value="Maharashtra")

        st.markdown("##### Behavioral Features")
        row4 = st.columns(3)
        with row4[0]:
            txn_freq = st.number_input("Transaction Frequency", min_value=0, max_value=100, value=3)
        with row4[1]:
            amt_dev = st.number_input("Transaction Amount Deviation", min_value=-100.0, max_value=100.0, value=5.0, step=1.0)
        with row4[2]:
            days_since = st.number_input("Days Since Last Transaction", min_value=0, max_value=365, value=10)

        submitted = st.form_submit_button("🔍 Predict", use_container_width=True)

    if submitted:
        try:
            date_str = txn_date.strftime("%Y-%m-%d")
            time_str = txn_time.strftime("%H:%M:%S")
            row_data = {
                "Date": date_str,
                "Time": time_str,
                "Transaction_Type": txn_type,
                "Payment_Gateway": gateway,
                "Transaction_City": txn_city,
                "Transaction_State": txn_state,
                "Device_OS": device_os,
                "Transaction_Frequency": txn_freq,
                "Merchant_Category": merchant_cat,
                "Transaction_Channel": txn_channel,
                "Transaction_Amount_Deviation": amt_dev,
                "Days_Since_Last_Transaction": days_since,
                "amount": amount_val,
            }
            input_df = pd.DataFrame([row_data])
            input_df = derive_datetime_features(input_df)
            result = predict_frame(input_df, threshold)

            prob = float(result["fraud_probability"].iloc[0])
            pred = int(result["predicted_fraud"].iloc[0])

            st.divider()
            rc1, rc2 = st.columns(2)
            rc1.metric("Fraud Probability", f"{prob:.2%}")
            rc2.metric("Prediction", "🚨 Potential Fraud" if pred else "✅ Not Flagged")

            if pred:
                st.error(f"This transaction exceeds the fraud threshold ({threshold:.3f}).")
            else:
                st.success(f"This transaction is below the fraud threshold ({threshold:.3f}).")

            with st.expander("View full prediction details"):
                st.dataframe(result, use_container_width=True)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

# ── batch CSV ────────────────────────────────────────────────────────────
with tab_batch:
    st.subheader("Batch CSV Prediction")
    st.write(
        "Upload a CSV with transaction data. If it contains raw `Date` and `Time` columns, "
        "calendar features will be derived automatically. Otherwise, supply the 18 required feature columns."
    )
    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded is not None:
        try:
            batch_df = pd.read_csv(uploaded)
            st.write(f"Uploaded **{len(batch_df)}** rows × **{len(batch_df.columns)}** columns")

            # Derive datetime features if raw Date/Time are present
            if "Date" in batch_df.columns or "Time" in batch_df.columns:
                batch_df = derive_datetime_features(batch_df)
                st.info("Derived calendar/time features from Date and Time columns.")

            # Drop ID columns that shouldn't be in features
            id_cols = ["Transaction_ID", "Customer_ID", "Merchant_ID", "Device_ID",
                       "IP_Address", "Transaction_Status", "fraud"]
            to_drop = [c for c in id_cols if c in batch_df.columns]
            if to_drop:
                st.caption(f"Dropping non-feature columns: {to_drop}")

            predict_df = batch_df.drop(columns=[c for c in to_drop if c in batch_df.columns], errors="ignore")

            missing, extra = validate_columns(predict_df)
            if missing:
                st.error(f"Missing required columns: {missing}")
            else:
                if extra:
                    st.caption(f"Extra columns (ignored for prediction): {extra}")
                if predict_df.empty:
                    st.warning("The uploaded CSV contains no rows.")
                else:
                    result = predict_frame(predict_df, threshold)
                    fraud_count = int(result["predicted_fraud"].sum())
                    fc1, fc2, fc3 = st.columns(3)
                    fc1.metric("Total Rows", len(result))
                    fc2.metric("Flagged as Fraud", fraud_count)
                    fc3.metric("Fraud Rate", f"{fraud_count / len(result):.1%}")

                    st.dataframe(
                        result.head(200).style.apply(
                            lambda row: ["background-color: #ffe0e0" if row.get("predicted_fraud") == 1
                                         else "" for _ in row],
                            axis=1,
                        ),
                        use_container_width=True,
                    )
                    st.download_button(
                        "⬇️ Download Predictions CSV",
                        data=result.to_csv(index=False).encode("utf-8"),
                        file_name="upi_fraud_predictions.csv",
                        mime="text/csv",
                    )
        except Exception as exc:
            st.error(f"Could not process CSV: {exc}")

# ── evaluation ───────────────────────────────────────────────────────────
with tab_eval:
    st.subheader("Model Evaluation Results")

    if METRICS_PATH.exists():
        with open(METRICS_PATH, encoding="utf-8") as f:
            metrics = json.load(f)
        st.markdown("### Final Test Metrics")
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("Test Accuracy", f"{metrics['test_accuracy']:.2%}")
        mc2.metric("Test Fraud Recall", f"{metrics['test_recall_fraud']:.2%}")
        mc3.metric("Test ROC-AUC", f"{metrics['test_roc_auc']:.4f}")

        with st.expander("Full test metrics JSON"):
            st.json(metrics)
    else:
        st.info("Final test metrics not generated yet.")

    if COMPARISON_PATH.exists():
        st.markdown("### Validation Model Comparison")
        comp_df = pd.read_csv(COMPARISON_PATH)
        st.dataframe(comp_df, use_container_width=True)

    st.markdown("### Evaluation Figures")
    fig_cols = st.columns(3)
    for i, name in enumerate(["confusion_matrix.png", "roc_curve.png", "precision_recall_curve.png"]):
        p = FIGURE_DIR / name
        if p.exists():
            with fig_cols[i]:
                st.image(str(p), caption=name.replace("_", " ").replace(".png", "").title(),
                         use_container_width=True)

    # SHAP figures
    shap_importance = FIGURE_DIR / "shap_feature_importance.png"
    shap_summary = FIGURE_DIR / "shap_summary.png"
    if shap_importance.exists() or shap_summary.exists():
        st.markdown("### SHAP Explainability")
        shap_cols = st.columns(2)
        if shap_importance.exists():
            with shap_cols[0]:
                st.image(str(shap_importance), caption="SHAP Feature Importance",
                         use_container_width=True)
        if shap_summary.exists():
            with shap_cols[1]:
                st.image(str(shap_summary), caption="SHAP Summary (Beeswarm)",
                         use_container_width=True)

# ── about ────────────────────────────────────────────────────────────────
with tab_about:
    st.subheader("About This Project")
    st.markdown("""
### UPI Fraud Detection — ML Prototype

This dashboard demonstrates a machine-learning pipeline for detecting potentially
fraudulent UPI (Unified Payments Interface) transactions.

#### ⚠️ Important Disclaimers

1. **Synthetic Dataset**: The training data contains synthetic/placeholder indicators
   (e.g., payment gateways named "Dummy Bank", "SamplePay", "Bank of Data"). Results
   are not transferable to real-world UPI transaction data without revalidation.

2. **Not Production-Ready**: This is an educational/prototype project. Do not deploy
   for real fraud detection without proper domain validation, regulatory review, and
   production-grade infrastructure.

3. **Suspiciously Strong Patterns**: Several categorical features show extremely high
   fraud-rate separation (e.g., `Transaction_Channel = Mobile` → ~84% fraud rate,
   `Merchant_Category = Bill Payment` → 0% fraud). These patterns are likely artifacts
   of synthetic data generation and would not hold in real-world data.

4. **Data Leakage Considerations**: `Transaction_Status` was excluded from training
   as it may be a post-outcome variable. The remaining features are assumed to be
   available at prediction time, but this should be validated against the actual
   business process.

#### Model Details

| Property | Value |
|---|---|
| Algorithm | Logistic Regression (class_weight=balanced) |
| Threshold | 0.425 (F1-optimized on validation set) |
| Features | 18 (7 categorical, 11 numeric) |
| Training Split | 60% train / 20% validation / 20% test |
| Dataset | 100,000 synthetic transactions |

#### Top SHAP Features
1. **Transaction_Amount_Deviation** (0.2194) — dominant driver
2. **Days_Since_Last_Transaction** (0.0995)
3. **Merchant_Category** (esp. Bill Payment)
4. **Transaction_Channel** (esp. In-store)
    """)
    st.divider()
    st.caption("Built with Streamlit, scikit-learn, XGBoost, and SHAP.")
