from __future__ import annotations
import json, os
from typing import Dict
from pathlib import Path

def ensure_dir(p: str | os.PathLike):
    Path(p).mkdir(parents=True, exist_ok=True)

def save_json(path: str, data: Dict):
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

def load_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
