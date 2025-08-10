from __future__ import annotations
from typing import Dict, Tuple, List
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import classification_report, accuracy_score, f1_score, roc_auc_score, confusion_matrix
from joblib import dump
from .data import detect_feature_types, Dataset
from .utils import ensure_dir, save_json

def make_pipeline(num_cols: List[str], cat_cols: List[str]) -> Pipeline:
    pre = ColumnTransformer(transformers=[
        ("num", StandardScaler(with_mean=False), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ])
    clf = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample"
    )
    return Pipeline([("pre", pre), ("rf", clf)])

def randomized_search(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, n_iter: int = 25) -> Dict:
    param_dist = {
        "rf__n_estimators": np.arange(200, 801, 100),
        "rf__max_depth": [None] + list(range(4, 21, 4)),
        "rf__min_samples_split": [2,4,6,8,10],
        "rf__min_samples_leaf": [1,2,3,4],
        "rf__max_features": ["sqrt", "log2", None],
        "rf__bootstrap": [True, False],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rs = RandomizedSearchCV(pipe, param_distributions=param_dist, n_iter=n_iter, cv=cv, n_jobs=-1, scoring="f1_macro", random_state=42, verbose=1)
    rs.fit(X, y)
    return {"best_params": rs.best_params_, "best_estimator": rs.best_estimator_}

def train_and_evaluate(data: Dataset, artifacts_dir: str = "artifacts", test_size: float = 0.2) -> Dict:
    X_train, X_test, y_train, y_test = train_test_split(data.X, data.y, test_size=test_size, stratify=data.y, random_state=42)
    num_cols, cat_cols = detect_feature_types(X_train)
    pipe = make_pipeline(num_cols, cat_cols)
    search = randomized_search(pipe, X_train, y_train, n_iter=30)
    model = search["best_estimator"]
    y_pred = model.predict(X_test)
    proba = None
    try:
        proba = model.predict_proba(X_test)[:,1]
    except Exception:
        pass

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
        "roc_auc": float(roc_auc_score(y_test, proba)) if proba is not None else None,
    }

    ensure_dir(artifacts_dir)
    dump(model, f"{artifacts_dir}/model.joblib")
    fi = getattr(model.named_steps["rf"], "feature_importances_", None)
    # Export importances aligned to transformed features if possible
    try:
        importances = fi.tolist() if fi is not None else []
    except Exception:
        importances = []
    # Save schema
    schema = {"num": num_cols, "cat": cat_cols, "columns": list(data.X.columns)}
    save_json(f"{artifacts_dir}/schema.json", schema)
    save_json(f"{artifacts_dir}/metrics.json", metrics)
    save_json(f"{artifacts_dir}/params.json", {k: (v if not hasattr(v,'tolist') else v.tolist()) for k,v in search["best_params"].items()})
    return {"model_path": f"{artifacts_dir}/model.joblib", "metrics": metrics, "schema": schema}

def plot_feature_importance(model_path: str, out_png: str = "artifacts/feature_importance.png"):
    from joblib import load
    import matplotlib.pyplot as plt
    model = load(model_path)
    rf = model.named_steps["rf"]
    fi = getattr(rf, "feature_importances_", None)
    if fi is None:
        return None
    # Get transformed feature names
    pre = model.named_steps["pre"]
    num_names = pre.transformers_[0][2]
    cat_encoder = pre.transformers_[1][1]
    cat_names = list(cat_encoder.get_feature_names_out(pre.transformers_[1][2]))
    names = list(num_names) + cat_names
    importances = fi
    order = importances.argsort()[::-1][:30]
    plt.figure(figsize=(8,6))
    plt.barh([names[i] for i in order][::-1], importances[order][::-1])
    plt.xlabel("Feature importance")
    plt.tight_layout()
    ensure_dir(os.path.dirname(out_png) or ".")
    plt.savefig(out_png, dpi=200)
    return out_png

def shap_summary(model_path: str, X_sample: pd.DataFrame, out_png: str = "artifacts/shap_summary.png"):
    import shap, matplotlib.pyplot as plt
    from joblib import load
    model = load(model_path)
    rf = model.named_steps["rf"]
    pre = model.named_steps["pre"]
    X_enc = pre.fit_transform(X_sample)  # for plotting names we need encoder fit on sample
    explainer = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(X_enc)
    plt.figure()
    shap.summary_plot(shap_values, X_enc, show=False, max_display=20)
    ensure_dir(os.path.dirname(out_png) or ".")
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    return out_png
