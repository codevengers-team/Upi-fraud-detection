# UPI Fraud Detection — Antigravity Handoff

This folder contains a starter implementation and execution contract tailored to the supplied UPI fraud detection dataset and notebooks. Read `PROJECT_CONTEXT.md` for the actual schema, known notebook issues, saved metrics, and leakage/synthetic-pattern warnings. Antigravity must still rerun checks against the real data before claiming success.

## Known notebook checkpoint
The last reported completed notebook step is STEP 17: inspecting values by fraud label. The target is `fraud`; inspected features include:
- `Days_Since_Last_Transaction`
- `Transaction_Amount_Deviation`
- `Transaction_Frequency`
- `amount`

## Requirements
Python 3.10+ recommended.

Install:
```bash
python -m pip install -r requirements.txt
```

## Train
First confirm the dataset's path, target labels, and column semantics. Then:
```bash
python src/train.py --data path/to/your_dataset.csv --target fraud
```

Optional:
```bash
python src/train.py --data path/to/your_dataset.csv --target fraud --time-column timestamp
```

The time column is only a suggestion: use it only if it exists and is a valid event timestamp. Inspect the code and dataset before choosing a split strategy. This starter defaults to stratified random splitting and should be adapted if the dataset has chronological or customer-group structure.

## Run the app
After training succeeds:
```bash
streamlit run app.py
```

The app supports batch CSV prediction and, when the artifact metadata permits it, manual prediction using the saved feature schema. Do not enter synthetic feature values to stand in for unavailable transaction history.

## Outputs
- `models/final_pipeline.joblib`
- `models/metadata.json`
- `outputs/metrics/model_comparison.csv`
- `outputs/metrics/final_test_metrics.json`
- `outputs/figures/`
- `FINAL_HANDOFF.md` (created by Antigravity after actual execution)

## Important
- Do not report metrics until the code has been run on the real dataset.
- Keep an untouched test set for final reporting.
- Threshold selection belongs on validation data, not the test set.
- Audit post-outcome features and leakage before trusting results.
