# Random Forest Actuals

A production-friendly Random Forest classifier with a real training pipeline, cross-validation, hyperparameter search, feature importance plots, SHAP explanations, a CLI, and a FastAPI prediction service. Author: Lord Nibbler.

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install -e .[all]

# Generate a synthetic dataset (or drop your own CSV in data/)
rainforest generate-data --rows 2000 --classes 2 --out data/train.csv

# Train with randomized search + CV and save artifacts/
rainforest train --data data/train.csv --target target

# Evaluate on a held-out split and write metrics + plots
rainforest evaluate --data data/train.csv --target target

# Explain with SHAP (TreeExplainer) and save a summary plot
rainforest explain --data data/train.csv --target target

# Serve a prediction API that loads artifacts/model.joblib
uvicorn rainforest.api:app --reload
```

## Data format

Accepts a CSV with mixed numeric and categorical columns. Specify the target column via `--target`. If unspecified, the CLI looks for `target`.

## Artifacts

- `artifacts/model.joblib` — trained Pipeline with preprocessor + RandomForestClassifier
- `artifacts/metrics.json` — accuracy, f1, roc_auc, confusion matrix, per-class metrics
- `artifacts/feature_importance.csv` — mean decrease impurity importances
- `artifacts/params.json` — best hyperparameters
- `artifacts/shap_summary.png` — SHAP beeswarm (if SHAP available)
- `artifacts/schema.json` — columns and dtypes captured at train time
