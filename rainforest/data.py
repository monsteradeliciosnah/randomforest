from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, List, Optional
import pandas as pd

@dataclass
class Dataset:
    X: pd.DataFrame
    y: pd.Series

def load_csv(path: str, target: str) -> Dataset:
    df = pd.read_csv(path)
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in CSV")
    y = df[target]
    X = df.drop(columns=[target])
    return Dataset(X=X, y=y)

def detect_feature_types(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    cat = [c for c in df.columns if df[c].dtype == "object"]
    num = [c for c in df.columns if c not in cat]
    return num, cat
