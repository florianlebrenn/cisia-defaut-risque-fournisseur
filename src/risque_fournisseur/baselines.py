"""Baselines of section 8.6 and the provisional model of phase 5 (P4.05).

``RuleScore`` ranks suppliers by one variable alone: the simple rule a buyer could apply without a
model (R2). Its direction and the value given to an empty cell are learned on the training part of
each fold, like any other preparation. ``save_baseline`` fits the logistic baseline on the whole
training set and writes it with a metadata file holding its SHA-256, its inputs and the data it was
trained on; the notebook reads it back and checks the hash.
"""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from risque_fournisseur.config import find_project_root, get_settings
from risque_fournisseur.preparation import INPUTS, build_preparation

MODEL_DIR = "models"
BASELINE = "baseline_logistic_v1"


class RuleScore(ClassifierMixin, BaseEstimator):
    """Score = one column alone; empty cells get the training median; direction learned in fit."""

    def __init__(self, column: str):
        self.column = column

    def fit(self, X, y):
        values = X[self.column].astype(float)
        self.classes_ = np.unique(y)
        self.median_ = values.median()
        filled = values.fillna(self.median_)
        self.higher_is_risk_ = bool(roc_auc_score(y, filled) >= 0.5)
        self.mean_, self.scale_ = filled.mean(), filled.std() or 1.0
        return self

    def predict_proba(self, X):
        z = (X[self.column].astype(float).fillna(self.median_) - self.mean_) / self.scale_
        risk = 1 / (1 + np.exp(-(z if self.higher_is_risk_ else -z)))
        return np.column_stack([1 - risk, risk])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def logistic_baseline() -> Pipeline:
    return Pipeline(
        [
            ("prepare", build_preparation(scale=True)),
            ("model", LogisticRegression(class_weight="balanced", max_iter=2000)),
        ]
    )


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_model_dir(name: str = BASELINE) -> Path:
    return find_project_root() / MODEL_DIR / name


def save_baseline(X: pd.DataFrame, y: pd.Series, data_manifest: dict) -> dict:
    """Fit on the whole training set, write ``model.joblib`` and ``metadata.json``."""
    model = logistic_baseline().fit(X, y)
    out = get_model_dir()
    out.mkdir(parents=True, exist_ok=True)
    path = out / "model.joblib"
    joblib.dump(model, path)
    metadata = {
        "name": BASELINE,
        "role": "provisional model for phase 5 (API, image, flow); not the final model",
        "sha256": sha256(path),
        "inputs": list(INPUTS),
        "training_rows": len(X),
        "positives": int(y.sum()),
        "data": {
            "version": data_manifest["version"],
            "files": {k: v["sha256"] for k, v in data_manifest["files"].items()},
        },
        "random_seed": get_settings().random_seed,
        "versions": {p: version(p) for p in ("scikit-learn", "pandas", "numpy", "joblib")},
        "decision_threshold": None,  # chosen at P4.12, by cost and audit capacity
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def load_baseline() -> tuple[Pipeline, dict]:
    """The saved baseline and its metadata, after checking the hash."""
    out = get_model_dir()
    metadata = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    if sha256(out / "model.joblib") != metadata["sha256"]:
        raise ValueError("model.joblib: SHA-256 differs from metadata.json")
    return joblib.load(out / "model.joblib"), metadata


if __name__ == "__main__":
    from risque_fournisseur.gold.export import MANIFEST, load_gold
    from risque_fournisseur.paths import get_gold_dir
    from risque_fournisseur.preparation import make_inputs

    features, outcomes = load_gold("gold_v2")
    train = outcomes["split"] == "train"
    manifest = json.loads((get_gold_dir("gold_v2") / MANIFEST).read_text(encoding="utf-8"))
    X, y = make_inputs(features[train]), outcomes.loc[train, "risque_defaut"]
    saved = save_baseline(X, y, manifest)
    print(f"{saved['name']}: {saved['training_rows']} rows, sha256 {saved['sha256']}")
