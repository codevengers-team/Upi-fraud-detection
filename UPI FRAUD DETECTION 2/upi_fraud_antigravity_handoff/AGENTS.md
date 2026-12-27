# Antigravity execution contract — UPI Fraud Detection

Read this file first. The current notebook progress ends at STEP 17, "Inspect feature values by fraud label", using target `fraud` and features:
- `Days_Since_Last_Transaction`
- `Transaction_Amount_Deviation`
- `Transaction_Frequency`
- `amount`

## Rules
1. Inspect the existing workspace, notebook, data, scripts, model artifacts and app before editing.
2. Preserve existing work and back up files before destructive changes.
3. Treat `src/` in this handoff as a reusable starter implementation, not proof that the existing project schema is identical.
4. Confirm the real dataset path, target labels, column names, data provenance, and feature availability at prediction time.
5. Do not guess metrics, data source, model results, or successful tests.
6. Avoid leakage: fit preprocessing only on training data; perform resampling only inside training folds/pipeline; select threshold on validation data, not the final test set.
7. If transaction chronology or customer groups make random splits unrealistic, evaluate time/group-aware splitting and document the choice.
8. Remove post-outcome columns only when justified by the schema and data dictionary; never silently assume column semantics.
9. The app must use the exact saved model pipeline and feature schema. Do not fill required fields with fake defaults.
10. Run the notebook, training, tests and app where possible. Report real results and exact blockers.
11. Continue through all tasks even if one is blocked; do not stop after generating code.
12. Do not overwrite the original notebook. Create a backup or a clearly named final copy if modifying it.
13. Keep data private; do not upload transaction data to external services.
14. Do not claim the model is production-ready or prevents all fraud.

## Required work
- Audit current work and continue after STEP 17.
- Complete EDA and leakage audit.
- Train and compare suitable models.
- Evaluate imbalance strategies and thresholds correctly.
- Generate SHAP explanations if package/model support allows.
- Integrate Streamlit with validated input schema and batch CSV prediction.
- Generate diagrams and documentation.
- Test all deliverables and write `FINAL_HANDOFF.md`.

## Suggested execution order
1. Inspect and backup.
2. Identify dataset and schema.
3. Run the starter CLI (`python src/train.py --data PATH --target fraud`) only after confirming its assumptions.
4. Adapt feature exclusions and split strategy based on actual data.
5. Run tests, launch app, generate diagrams, update docs.
6. Produce final report with real metrics, test status, files changed, command to run app, and unresolved blockers.
