# Project-specific context for Antigravity — READ BEFORE EDITING

## Actual files supplied
- `fraud_detection_data_100000(1).csv`
- `UPI_Fraud_Detection_Customized.ipynb`
- `02_Model_Comparison.ipynb`
- `model_comparison_results.csv`

## Actual dataset schema
The CSV has 100,000 rows and these 20 columns:
`Transaction_ID`, `Date`, `Time`, `Merchant_ID`, `Customer_ID`, `Device_ID`,
`Transaction_Type`, `Payment_Gateway`, `Transaction_City`, `Transaction_State`,
`IP_Address`, `Transaction_Status`, `Device_OS`, `Transaction_Frequency`,
`Merchant_Category`, `Transaction_Channel`, `Transaction_Amount_Deviation`,
`Days_Since_Last_Transaction`, `amount`, `fraud`.

Target: `fraud`, where 0 is legitimate and 1 is fraud (verify this mapping in source).
Notebook outputs report 80,001 class-0 rows and 19,999 class-1 rows (about 80/20).
Notebook outputs report no missing values, no exact duplicate rows, and no duplicate Transaction_ID values. Recheck against the actual file when running.

## Known notebook progress and problems
- `UPI_Fraud_Detection_Customized.ipynb` contains an initial investigation, preprocessing and feature-engineering steps through STEP 7.
- `02_Model_Comparison.ipynb` contains the model comparison, feature ablation, correlation analysis and STEP 17 inspection of:
  `Days_Since_Last_Transaction`, `Transaction_Amount_Deviation`, `Transaction_Frequency`, `amount`.
- The STEP 17 cell is duplicated in the model-comparison notebook.
- The model-comparison notebook's final cell saves `model_comparison_results.csv`.
- The notebooks read `fraud_detection_data_100000.csv`, but the supplied upload is named `fraud_detection_data_100000(1).csv`. Update paths robustly; do not rename or duplicate data unnecessarily.
- The initial notebook's EDA once checked `Transaction_Amount`, but the actual column is `amount`. Use the real name.
- The first notebook extracts date/time features from `Date` and `Time`, then drops raw `Date` and `Time`.
- Current raw CSV does not contain `Transaction_Year`, `Transaction_Month`, `Transaction_Day`, `Transaction_DayOfWeek`, `Is_Weekend`, `Transaction_Hour`, or `Transaction_Minute`; these are derived by notebook code.
- Do not include raw high-cardinality identifiers (`Transaction_ID`, `Customer_ID`, `Merchant_ID`, `Device_ID`, `IP_Address`) as ordinary predictive features without a compelling, documented reason.
- `Transaction_Status` is excluded from the current model pipeline. Keep it excluded unless a domain/data audit proves it is known before the prediction point. Status may be post-transaction/outcome-related and can leak information.

## Saved model-comparison results (from uploaded CSV; not independently recomputed here)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.93545 | 0.812313 | 0.88075 | 0.845148 | 0.980102 | 0.898912 |
| Decision Tree | 0.94945 | 0.798244 | 1.00000 | 0.887804 | 0.980022 | 0.885109 |
| Random Forest | 0.94940 | 0.798204 | 0.99975 | 0.887680 | 0.979985 | 0.891851 |

These are existing saved results, not a guarantee that a fresh run will reproduce them. Determine whether these metrics were measured on a test set that was used repeatedly during feature ablation. If so, treat them as exploratory and create a fresh untouched holdout for final reporting if possible.

## Important synthetic-pattern/leakage warning
Notebook EDA outputs show very strong category associations:
- `Transaction_Channel = Mobile`: fraud rate about 83.99%.
- `Merchant_Category = Bill Payment`: 0 fraud cases in 15,151 rows.
- `Financial services and Taxes`: about 86.38% fraud.
- `Investment`: about 86.29% fraud.
- `Other`: about 85.99% fraud.
- `Brand Vouchers and OTT`: about 85.19% fraud.
- `Transaction_Status` fraud rates vary substantially, but the notebook excludes it from the main models.

These patterns may be real, synthetic, or reflect how the target was generated. Do not claim the dataset is real-world, UPI-specific, or production-grade without verifiable provenance. The `Payment_Gateway` values include generic/placeholder-like names (e.g. `Dummy Bank`, `SamplePay`, `Bank of Data`) alongside `UPI Pay`. Explicitly investigate dataset provenance and possible target construction / synthetic labels. Report this as a limitation if source documentation cannot establish otherwise.

## Required action
Antigravity must inspect both notebooks, reconcile their logic, remove duplicate STEP 17 code only in a copied/final notebook if useful, update file paths, continue from STEP 18, run the full pipeline where feasible, and document all fixes. Preserve originals. Make `src/train.py` handle `Date` and `Time` correctly and ensure training and app use the same derived feature schema.
