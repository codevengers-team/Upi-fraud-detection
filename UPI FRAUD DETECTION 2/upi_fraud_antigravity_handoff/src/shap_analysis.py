"""Generate SHAP explanations for the best fraud detection model."""
from __future__ import annotations
import warnings
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
FIGURE_DIR = ROOT / "outputs" / "figures"

def main():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    
    artifact = joblib.load(MODEL_DIR / "final_pipeline.joblib")
    pipeline = artifact["pipeline"]
    feature_columns = artifact["feature_columns"]
    selected_model = artifact.get("selected_model", "Unknown")
    
    print(f"Model: {selected_model}")
    print(f"Features: {len(feature_columns)}")
    
    # Load data for SHAP background
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--target", default="fraud")
    args = parser.parse_args()
    
    from train import load_dataset, prepare_features
    X_raw, y = load_dataset(args.data, args.target)
    X, num_cols, cat_cols, dropped, unsupported = prepare_features(
        X_raw, {"Customer_ID", "Merchant_ID", "Device_ID", "IP_Address", "Transaction_Status"}
    )
    
    # Get preprocessed data
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    
    X_transformed = preprocessor.transform(X)
    
    # Get feature names after transformation
    feature_names = []
    for name, trans, cols in preprocessor.transformers_:
        if name == "num":
            feature_names.extend(cols)
        elif name == "cat":
            encoder = trans.named_steps["encoder"]
            feature_names.extend(encoder.get_feature_names_out(cols).tolist())
    
    # Use a sample for SHAP (full dataset is too large)
    np.random.seed(42)
    sample_idx = np.random.choice(len(X), min(500, len(X)), replace=False)
    
    if hasattr(X_transformed, 'toarray'):
        X_sample = X_transformed[sample_idx].toarray()
    else:
        X_sample = X_transformed[sample_idx] if isinstance(X_transformed, np.ndarray) else X_transformed[sample_idx].toarray()
    
    print(f"Computing SHAP values on {len(sample_idx)} samples...")
    
    model_name = selected_model.lower()
    if "tree" in model_name or "forest" in model_name or "xgb" in model_name:
        try:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_sample)
            # For binary classification, TreeExplainer may return list [class0, class1]
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # class 1 = fraud
        except Exception as e:
            print(f"TreeExplainer failed ({e}), falling back to KernelExplainer...")
            bg = shap.sample(X_sample, min(100, len(X_sample)))
            explainer = shap.KernelExplainer(model.predict_proba, bg)
            shap_values = explainer.shap_values(X_sample[:100])
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
            X_sample = X_sample[:100]
    else:
        bg = shap.sample(X_sample, min(100, len(X_sample)))
        explainer = shap.KernelExplainer(model.predict_proba, bg)
        shap_values = explainer.shap_values(X_sample[:100])
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        X_sample = X_sample[:100]
    
    print(f"SHAP values shape: {np.array(shap_values).shape}")
    
    # Summary bar plot
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_sample, feature_names=feature_names, 
                      plot_type="bar", show=False, max_display=20)
    plt.title(f"SHAP Feature Importance — {selected_model}")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "shap_feature_importance.png", dpi=180, bbox_inches='tight')
    plt.close()
    print(f"Saved: {FIGURE_DIR / 'shap_feature_importance.png'}")
    
    # Summary beeswarm plot
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_sample, feature_names=feature_names,
                      show=False, max_display=20)
    plt.title(f"SHAP Summary — {selected_model}")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "shap_summary.png", dpi=180, bbox_inches='tight')
    plt.close()
    print(f"Saved: {FIGURE_DIR / 'shap_summary.png'}")
    
    # Top features report — handle 3D SHAP arrays (binary classification)
    sv = np.array(shap_values)
    if sv.ndim == 3:
        sv = sv[:, :, 1]  # class 1 = fraud
    mean_abs = np.abs(sv).mean(axis=0)
    top_indices = np.argsort(mean_abs)[::-1][:20]
    print("\nTop 20 features by mean |SHAP|:")
    for i, idx in enumerate(top_indices):
        idx = int(idx)
        name = feature_names[idx] if idx < len(feature_names) else f"feature_{idx}"
        print(f"  {i+1}. {name}: {mean_abs[idx]:.4f}")
    
    print("\nSHAP analysis complete.")

if __name__ == "__main__":
    main()
