"""
Classifier side of the pipeline. Runs in its own worker process.

This module must never import torch: on macOS torch and xgboost each bundle
their own OpenMP runtime, and having both in one process makes the ResNet
forward pass deadlock (or segfault) once the XGBoost booster is loaded.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODELS_DIR = Path(__file__).resolve().parent.parent / "Models"
DOMAINS = ["Banks", "Fashion", "Homeware", "Universities"]

DIMENSIONS = [
    {"key": "AE", "name": "Aesthetics", "file": "MLP_ViT_AE_baseline.joblib",
     "backbone": "vit", "algo": "MLP (ViT)"},
    {"key": "TRU", "name": "Trust", "file": "RandomForest_ResNet-50_TRU_baseline.joblib",
     "backbone": "resnet", "algo": "Random Forest (ResNet-50)"},
    {"key": "US", "name": "Usability", "file": "RandomForest_ResNet-50_US_optimized.joblib",
     "backbone": "resnet", "algo": "Random Forest (ResNet-50)"},
    {"key": "PROTO", "name": "Prototypicality", "file": "XGBoost_ResNet-50_PROTO_optimized.joblib",
     "backbone": "resnet", "algo": "XGBoost (ResNet-50)"},
]

_models = {}


def load():
    """Worker initializer: load all four pipelines once."""
    import warnings
    warnings.filterwarnings("ignore")
    for d in DIMENSIONS:
        m = joblib.load(MODELS_DIR / d["file"])
        _models[d["key"]] = (m, list(map(str, m.feature_names_in_)))


def _row(feats, prefix, domain, columns):
    values = {f"{prefix}_{i}": float(v) for i, v in enumerate(feats)}
    for dom in DOMAINS:
        values[f"domain_{dom}"] = 1.0 if dom == domain else 0.0
    return pd.DataFrame([[values[c] for c in columns]], columns=columns)


def predict(features: dict, domain: str) -> list[dict]:
    """features = {"resnet": [2048 floats], "vit": [768 floats]}. Class 1 = Good."""
    out = []
    for d in DIMENSIONS:
        model, columns = _models[d["key"]]
        row = _row(np.asarray(features[d["backbone"]]), d["backbone"], domain, columns)
        proba = model.predict_proba(row)[0]
        p_good = float(proba[list(model.classes_).index(1)])
        out.append({
            "key": d["key"], "name": d["name"], "algo": d["algo"], "file": d["file"],
            "label": "Good" if p_good >= 0.5 else "Bad",
            "prob_good": round(p_good, 4),
        })
    return out
