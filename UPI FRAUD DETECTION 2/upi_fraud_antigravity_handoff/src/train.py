"""Train and evaluate baseline fraud classifiers.

Usage:
    python src/train.py --data path/to/data.csv --target fraud

This is a schema-aware starter. Inspect feature semantics before using it in a
final report. It does not automatically know whether a column leaks the target.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
    ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
METRIC_DIR = ROOT / "outputs" / "metrics"
FIGURE_DIR = ROOT / "outputs" / "figures"

# These columns are common identifiers or potentially post-outcome fields.
# They are suggestions only; inspect each column's meaning before excluding it.
DEFAULT_EXCLUDE = {
    "transaction_id", "transactionid", "id",
    "transaction_status", "status"
}


def load_dataset(path: str | Path, target: str) -> tuple[pd.DataFrame, pd.Series]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    elif path.suffix.lower() in {".parquet", ".pq"}:
        df = pd.read_parquet(path)
    else:
        raise ValueError("Supported formats are CSV and Parquet.")
    if target not in df.columns:
        raise ValueError(
            f"Target '{target}' not found. Available columns: {df.columns.tolist()}"
        )
    df = df.dropna(subset=[target]).copy()
    # Drop exact duplicate rows only; preserve a record of this operation in logs.
    duplicate_count = int(df.duplicated().sum())
    if duplicate_count:
        warnings.warn(f"Found {duplicate_count} exact duplicate rows; dropping them.")
        df = df.drop_duplicates().copy()
    y = df[target]
    X = df.drop(columns=[target]).copy()

    # Binary target must be encoded clearly. Numeric {0,1} is expected by this
    # starter so the positive class is unambiguously fraud=1.
    labels = set(pd.Series(y).dropna().unique().tolist())
    if labels != {0, 1} and labels != {0.0, 1.0}:
        raise ValueError(
            f"Expected binary target values 0 and 1, got {sorted(map(str, labels))}. "
            "Map the actual fraud class to 1 explicitly after verifying the dataset."
        )
    y = y.astype(int)
    return X, y


def prepare_features(X: pd.DataFrame, exclude: set[str] | None = None):
    exclude = exclude or set()
    # Remove common identifiers/status fields only by normalized exact name.
    automatic = {
        c for c in X.columns
        if c.strip().lower() in DEFAULT_EXCLUDE
    }
    drop = sorted(automatic | set(exclude))
    X = X.drop(columns=[c for c in drop if c in X.columns]).copy()

    # Derive calendar/time features from this project's actual raw schema.
    # These features are valid only if Date and Time are known at prediction time.
    if "Date" in X.columns:
        dt = pd.to_datetime(X["Date"], errors="coerce")
        X["Transaction_Year"] = dt.dt.year
        X["Transaction_Month"] = dt.dt.month
        X["Transaction_Day"] = dt.dt.day
        X["Transaction_DayOfWeek"] = dt.dt.dayofweek
        X["Is_Weekend"] = dt.dt.dayofweek.ge(5).astype("float")
        X = X.drop(columns=["Date"])

    if "Time" in X.columns:
        tm = pd.to_datetime(
            X["Time"].astype("string"), format="%H:%M:%S", errors="coerce"
        )
        X["Transaction_Hour"] = tm.dt.hour
        X["Transaction_Minute"] = tm.dt.minute
        X = X.drop(columns=["Time"])

    # Also support a combined timestamp column in datasets that use that schema.
    if "timestamp" in X.columns:
        ts = pd.to_datetime(X["timestamp"], errors="coerce", utc=True)
        X["timestamp_hour"] = ts.dt.hour
        X["timestamp_day"] = ts.dt.day
        X["timestamp_month"] = ts.dt.month
        X["timestamp_dayofweek"] = ts.dt.dayofweek
        X = X.drop(columns=["timestamp"])

    # Convert infinities to missing values; imputers are fitted on training data.
    X = X.replace([np.inf, -np.inf], np.nan)
    cat_cols = X.select_dtypes(
        include=["object", "category", "string", "bool"]
    ).columns.tolist()
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    unsupported = [c for c in X.columns if c not in cat_cols and c not in num_cols]
    if unsupported:
        X = X.drop(columns=unsupported)
    if not num_cols and not cat_cols:
        raise ValueError("No usable feature columns remain after preprocessing.")
    return X, num_cols, cat_cols, drop, unsupported


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    transformers = []
    if num_cols:
        transformers.append((
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            num_cols
        ))
    if cat_cols:
        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]),
            cat_cols
        ))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def safe_auc(metric_fn, y_true, probabilities):
    try:
        return float(metric_fn(y_true, probabilities))
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="CSV or Parquet path")
    parser.add_argument("--target", default="fraud")
    parser.add_argument(
        "--exclude", nargs="*", default=[],
        help="Additional columns to exclude after a leakage review"
    )
    parser.add_argument(
        "--time-column", default=None,
        help="Reserved for a future explicit temporal split implementation; not used automatically"
    )
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--validation-size", type=float, default=0.20)
    args = parser.parse_args()

    if not (0.05 <= args.test_size <= 0.4):
        raise ValueError("--test-size must be between 0.05 and 0.4.")
    if not (0.05 <= args.validation_size <= 0.4):
        raise ValueError("--validation-size must be between 0.05 and 0.4.")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    X_raw, y = load_dataset(args.data, args.target)
    X, num_cols, cat_cols, dropped, unsupported = prepare_features(
        X_raw, set(args.exclude)
    )
    print(f"Dataset rows: {len(X)}")
    print(f"Feature count: {X.shape[1]}")
    print(f"Target distribution:\n{y.value_counts().sort_index()}")
    print(f"Numerical features: {num_cols}")
    print(f"Categorical features: {cat_cols}")
    print(f"Dropped identifier/status columns: {dropped}")
    if unsupported:
        print(f"Dropped unsupported columns: {unsupported}")
    print(
        "IMPORTANT: confirm that remaining features are available at prediction "
        "time and do not leak the target."
    )

    # Hold out test first, then split the remaining training portion into train/val.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y
    )
    relative_val = args.validation_size / (1 - args.test_size)
    if relative_val >= 0.9:
        raise ValueError("Validation fraction is too large relative to test split.")
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=relative_val, random_state=42, stratify=y_dev
    )

    candidates = {
        "Logistic Regression": LogisticRegression(
            max_iter=1500, class_weight="balanced", random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced", min_samples_leaf=2, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, class_weight="balanced_subsample",
            min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
    }
    try:
        from xgboost import XGBClassifier
        neg = int((y_train == 0).sum())
        pos = int((y_train == 1).sum())
        scale_pos_weight = neg / max(pos, 1)
        candidates["XGBoost"] = XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss", random_state=42, n_jobs=-1
        )
    except ImportError:
        print("xgboost is not installed; skipping XGBoost.")

    results = []
    fitted = {}
    validation_probs = {}
    for name, estimator in candidates.items():
        pipe = Pipeline([
            ("preprocessor", build_preprocessor(num_cols, cat_cols)),
            ("model", estimator)
        ])
        try:
            pipe.fit(X_train, y_train)
            p = pipe.predict_proba(X_val)[:, 1]
            pred = (p >= 0.5).astype(int)
            row = {
                "model": name,
                "accuracy": float(accuracy_score(y_val, pred)),
                "precision_fraud": float(precision_score(y_val, pred, zero_division=0)),
                "recall_fraud": float(recall_score(y_val, pred, zero_division=0)),
                "f1_fraud": float(f1_score(y_val, pred, zero_division=0)),
                "pr_auc": safe_auc(average_precision_score, y_val, p),
                "roc_auc": safe_auc(roc_auc_score, y_val, p),
            }
            results.append(row)
            fitted[name] = pipe
            validation_probs[name] = p
            print(f"\n{name}\n{classification_report(y_val, pred, zero_division=0)}")
        except Exception as exc:
            warnings.warn(f"Model '{name}' failed and will be skipped: {exc}")

    if not results:
        raise RuntimeError("All candidate models failed. See error output above.")

    results_df = pd.DataFrame(results).sort_values(
        ["pr_auc", "recall_fraud"], ascending=False, na_position="last"
    )
    results_df.to_csv(METRIC_DIR / "model_comparison.csv", index=False)
    print("\nValidation comparison:\n", results_df.to_string(index=False))

    best_name = str(results_df.iloc[0]["model"])
    best_pipe = fitted[best_name]
    best_val_prob = validation_probs[best_name]

    # Select a threshold on validation data: maximize F1 as a simple baseline.
    # A business-specific cost function may be better; document if substituted.
    threshold_rows = []
    for threshold in np.arange(0.05, 0.951, 0.025):
        pred = (best_val_prob >= threshold).astype(int)
        threshold_rows.append({
            "threshold": round(float(threshold), 3),
            "precision_fraud": float(precision_score(y_val, pred, zero_division=0)),
            "recall_fraud": float(recall_score(y_val, pred, zero_division=0)),
            "f1_fraud": float(f1_score(y_val, pred, zero_division=0))
        })
    threshold_df = pd.DataFrame(threshold_rows)
    threshold_df.to_csv(METRIC_DIR / "threshold_comparison.csv", index=False)
    selected_threshold = float(
        threshold_df.sort_values(
            ["f1_fraud", "recall_fraud"], ascending=False
        ).iloc[0]["threshold"]
    )

    # Final test evaluation uses the selected model and validation-selected threshold.
    test_prob = best_pipe.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= selected_threshold).astype(int)
    test_metrics = {
        "selected_model": best_name,
        "threshold_selected_on_validation": selected_threshold,
        "test_accuracy": float(accuracy_score(y_test, test_pred)),
        "test_precision_fraud": float(precision_score(y_test, test_pred, zero_division=0)),
        "test_recall_fraud": float(recall_score(y_test, test_pred, zero_division=0)),
        "test_f1_fraud": float(f1_score(y_test, test_pred, zero_division=0)),
        "test_pr_auc": safe_auc(average_precision_score, y_test, test_prob),
        "test_roc_auc": safe_auc(roc_auc_score, y_test, test_prob),
        "test_rows": int(len(y_test)),
        "test_fraud_count": int(y_test.sum()),
        "feature_columns": X.columns.tolist(),
        "target": args.target,
        "dropped_columns": dropped,
        "unsupported_columns": unsupported,
        "split": {
            "strategy": "stratified random split",
            "test_fraction": args.test_size,
            "validation_fraction_of_full_data": args.validation_size,
            "random_state": 42
        },
        "note": (
            "Verify random splitting is appropriate for the dataset. "
            "If data has temporal/customer-group structure, rerun with a suitable "
            "time/group-aware split before treating metrics as final."
        )
    }
    with open(METRIC_DIR / "final_test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)

    print("\nFINAL TEST METRICS")
    print(json.dumps(test_metrics, indent=2))
    print("\nFinal test classification report:")
    print(classification_report(y_test, test_pred, zero_division=0))

    ConfusionMatrixDisplay.from_predictions(
        y_test, test_pred,
        display_labels=["Legitimate (0)", "Fraud (1)"],
        cmap="Blues"
    )
    plt.title(f"Final Test Confusion Matrix — {best_name}")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "confusion_matrix.png", dpi=180)
    plt.close()

    try:
        RocCurveDisplay.from_predictions(y_test, test_prob)
        plt.title(f"ROC Curve — {best_name}")
        plt.tight_layout()
        plt.savefig(FIGURE_DIR / "roc_curve.png", dpi=180)
        plt.close()
    except Exception as exc:
        warnings.warn(f"ROC curve unavailable: {exc}")

    try:
        PrecisionRecallDisplay.from_predictions(y_test, test_prob)
        plt.title(f"Precision-Recall Curve — {best_name}")
        plt.tight_layout()
        plt.savefig(FIGURE_DIR / "precision_recall_curve.png", dpi=180)
        plt.close()
    except Exception as exc:
        warnings.warn(f"PR curve unavailable: {exc}")

    # Save model trained on train-only data to preserve validation threshold integrity.
    # For final deployment, a retrain on train+validation may be considered, but only
    # after preserving the selected feature schema and revalidating threshold behavior.
    artifact = {
        "pipeline": best_pipe,
        "feature_columns": X.columns.tolist(),
        "target": args.target,
        "threshold": selected_threshold,
        "selected_model": best_name
    }
    joblib.dump(artifact, MODEL_DIR / "final_pipeline.joblib")
    with open(MODEL_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({
            "selected_model": best_name,
            "target": args.target,
            "threshold": selected_threshold,
            "feature_columns": X.columns.tolist(),
            "dropped_columns": dropped,
            "validation_model_comparison": results,
            "test_metrics_file": str(METRIC_DIR / "final_test_metrics.json")
        }, f, indent=2)

    print(f"\nSaved model: {MODEL_DIR / 'final_pipeline.joblib'}")
    print(f"Saved metrics: {METRIC_DIR / 'final_test_metrics.json'}")
    print(f"Saved figures: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
