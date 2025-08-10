from __future__ import annotations
import typer, json
from rich import print
import pandas as pd
from sklearn.datasets import make_classification
from joblib import load
from .data import load_csv, Dataset
from .model import train_and_evaluate, plot_feature_importance, shap_summary
from .utils import ensure_dir

app = typer.Typer(help="Random Forest Actuals CLI")

@app.command()
def generate_data(rows: int = 2000, classes: int = 2, out: str = "data/train.csv", random_state: int = 42):
    X, y = make_classification(n_samples=rows, n_features=12, n_informative=6, n_redundant=2, n_classes=classes, random_state=random_state, class_sep=1.25, weights=None)
    import numpy as np, pandas as pd
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    # add a categorical feature
    df["cat"] = np.random.choice(["A","B","C"], size=rows, p=[0.5,0.3,0.2])
    df["target"] = y
    ensure_dir("data")
    df.to_csv(out, index=False)
    print(f"[green]Wrote[/green] {out} with shape {df.shape}")

@app.command()
def train(data: str = "data/train.csv", target: str = "target"):
    ds = load_csv(data, target)
    res = train_and_evaluate(ds)
    print(json.dumps(res["metrics"], indent=2))
    print(f"[cyan]Saved model to[/cyan] {res['model_path']}")

@app.command()
def evaluate(data: str = "data/train.csv", target: str = "target"):
    ds = load_csv(data, target)
    # retrain to produce artifacts; in a larger system we'd separate train/test files
    res = train_and_evaluate(ds)
    plot_feature_importance(res["model_path"])
    try:
        shap_summary(res["model_path"], ds.X.sample(n=min(200, len(ds.X)), random_state=42))
    except Exception as e:
        print(f"[yellow]SHAP skipped:[/yellow] {e}")
    print(json.dumps(res["metrics"], indent=2))

@app.command()
def predict_row(row: str = typer.Argument(..., help="JSON row matching training schema")):
    model = load("artifacts/model.joblib")
    schema = json.load(open("artifacts/schema.json"))
    import pandas as pd, json as j
    data = j.loads(row)
    df = pd.DataFrame([data])
    missing = [c for c in schema["columns"] if c not in df.columns]
    for m in missing:
        df[m] = None
    df = df[schema["columns"]]
    yhat = model.predict(df)[0]
    proba = None
    try:
        proba = float(model.predict_proba(df)[0].max())
    except Exception:
        pass
    print({"prediction": int(yhat) if hasattr(yhat, "item") else yhat, "confidence": proba})

if __name__ == "__main__":
    app()
