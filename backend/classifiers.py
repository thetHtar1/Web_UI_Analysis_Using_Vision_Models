"""
Classifier side of the pipeline. Runs in its own worker process.

This module must never import torch: on macOS torch and xgboost each bundle
their own OpenMP runtime, and having both in one process makes the ResNet
forward pass deadlock (or segfault) once an XGBoost booster is loaded.

Models are discovered from ../Models/<Domain>/<Algo>_<Backbone>_<DIM>_<variant>.joblib.
Each domain folder holds one model per dimension (AE, TRU, US, PROTO). The
"General" folder holds the cross-industry models, which additionally take a
domain one-hot (domain_Banks, domain_Fashion, ...).
"""

import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODELS_DIR = Path(__file__).resolve().parent.parent / "Models"

DIMENSION_NAMES = {"AE": "Aesthetics", "TRU": "Trust", "US": "Usability", "PROTO": "Prototypicality"}
DIMENSION_ORDER = list(DIMENSION_NAMES)

# feature-name prefix in the joblib -> backbone key used by app.py
BACKBONES = {"resnet": "ResNet-50", "vit": "ViT", "efficientnet": "EfficientNet-B0"}

ALGO_NAMES = {"MLP": "MLP", "RandomForest": "Random Forest", "XGBoost": "XGBoost",
              "LogisticRegression": "Logistic Regression"}

# folder name -> label shown in the UI (fixes the "Univeristies" folder spelling)
DOMAIN_LABELS = {"Univeristies": "Universities", "Ecommerce": "E-commerce"}

_registry = {}  # domain folder -> list of model entries (with the loaded pipeline)


def _label(folder: str) -> str:
    return DOMAIN_LABELS.get(folder, folder)


def load():
    """Worker initializer: discover and load every model under Models/<Domain>/."""
    import warnings
    warnings.filterwarnings("ignore")
    for folder in sorted(p for p in MODELS_DIR.iterdir() if p.is_dir()):
        entries = []
        for path in sorted(folder.glob("*.joblib")):
            dim = next((t for t in path.stem.split("_") if t in DIMENSION_NAMES), None)
            if dim is None:
                print(f"  skip {path.name}: no AE/TRU/US/PROTO in file name", flush=True)
                continue
            model = joblib.load(path)
            columns = list(map(str, model.feature_names_in_))
            prefix = next((b for b in BACKBONES if any(c.startswith(b + "_") for c in columns)), None)
            if prefix is None:
                print(f"  skip {path.name}: unknown feature columns", flush=True)
                continue
            algo = path.stem.split("_")[0]
            entries.append({
                "key": dim, "name": DIMENSION_NAMES[dim], "file": f"{folder.name}/{path.name}",
                "algo": ALGO_NAMES.get(algo, algo), "backbone": prefix,
                "backbone_name": BACKBONES[prefix],
                "domain_columns": [c for c in columns if c.startswith("domain_")],
                "model": model, "columns": columns,
            })
        if entries:
            entries.sort(key=lambda e: DIMENSION_ORDER.index(e["key"]))
            _registry[folder.name] = entries


def catalog() -> list[dict]:
    """Picklable description of the discovered domains/models for the API process."""
    out = []
    for folder, entries in _registry.items():
        hints = sorted({c[len("domain_"):] for e in entries for c in e["domain_columns"]})
        out.append({
            "key": folder, "label": _label(folder), "general": folder == "General",
            "domain_hints": [{"key": h, "label": _label(h)} for h in hints],
            "backbones": sorted({e["backbone"] for e in entries}),
            "models": [{k: e[k] for k in ("key", "name", "file", "algo", "backbone", "backbone_name")}
                       for e in entries],
        })
    # domain-specific first, General last
    out.sort(key=lambda d: (d["general"], d["label"]))
    return out


def _row(entry, features, domain_hint):
    feats = features[entry["backbone"]]
    prefix = entry["backbone"] + "_"
    values = []
    for c in entry["columns"]:
        if c.startswith(prefix):
            values.append(float(feats[int(c[len(prefix):])]))
        elif c.startswith("domain_"):
            values.append(1.0 if domain_hint and c == f"domain_{domain_hint}" else 0.0)
        else:
            # stray columns saved with the training data (e.g. "Unnamed: 2056");
            # verified unused by the trained models, so any constant is fine
            values.append(0.0)
    return pd.DataFrame([values], columns=entry["columns"])


def predict(domain: str, features: dict, domain_hint: str | None = None) -> list[dict]:
    """features = {"resnet": [...2048], "vit": [...768], "efficientnet": [...1280]}. Class 1 = Good."""
    out = []
    for e in _registry[domain]:
        proba = e["model"].predict_proba(_row(e, features, domain_hint))[0]
        p_good = float(proba[list(e["model"].classes_).index(1)])
        out.append({
            "key": e["key"], "name": e["name"], "algo": e["algo"], "file": e["file"],
            "backbone": e["backbone_name"],
            "label": "Good" if p_good >= 0.5 else "Bad",
            "prob_good": round(p_good, 4),
        })
    return out
