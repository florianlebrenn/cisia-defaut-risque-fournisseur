"""The two final models, refitted on the whole training set, saved and registered (P4.19).

``save_final`` writes ``model.joblib`` and ``metadata.json`` for each model; the decision rule
travels with the risk model (no probability threshold here: audit the first suppliers by expected
loss, within the audit capacity, then monitor), the bounds with the delay model. The test is not
read here: its single reading is in the notebook (section 9.9). ``register`` puts both models in
the MLflow registry under the alias ``champion``; a replay with the same file reuses its version.
The pickled pipelines hold classes of this package: loading them needs ``risque_fournisseur``.
The risk model also gets ``reference.json``, the training means its factors are read against
(plan 031); ``save_reference`` writes it for a saved model without refitting it.
"""

import json
from dataclasses import asdict
from importlib.metadata import version
from time import perf_counter

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from risque_fournisseur import factors
from risque_fournisseur.baselines import get_model_dir, sha256
from risque_fournisseur.carbon import measure
from risque_fournisseur.config import get_settings
from risque_fournisseur.preparation import DROPPED_DECOYS, DROPPED_ENRICHMENT, INPUTS
from risque_fournisseur.regression import (
    DELAY_BOUNDS,
    DROPPED_FOR_DELAY,
    RETAINED_ALPHA,
    TARGET,
    delay_pipeline,
    regression_scores,
)
from risque_fournisseur.retained import C, retained_pipeline
from risque_fournisseur.validation import cv_scores, cv_splits

RISK, DELAY = "risk_logistic_v1", "delay_ridge_v1"
REGISTERED = {RISK: "risque_fournisseur_defaut", DELAY: "risque_fournisseur_delai"}
ALIAS = "champion"


def decision_rule(features: pd.DataFrame, outcomes: pd.DataFrame) -> dict:
    """The operating rule of section 9.5, with the costs learned on the training set."""
    hypotheses = get_settings().hypotheses
    train = outcomes["split"] == "train"
    at_risk = outcomes.loc[train, "risque_defaut"].astype(bool)
    critical = features.loc[train, "criticite"] == "Elevee"
    broke = outcomes.loc[train, "incident_rupture_constate"].astype(bool)
    rates = {flag: float(broke[at_risk & (critical == flag)].mean()) for flag in (True, False)}
    return {
        "rank_by": "expected_loss = probability x miss cost of the category",
        "audits_per_review": hypotheses.audits_per_year.central,
        "panel_size": len(features),
        "audit_share": hypotheses.audits_per_year.central / len(features),
        "miss_cost_eur": {
            "critical": hypotheses.expected_miss_cost_eur(rates[True], critical=True),
            "other": hypotheses.expected_miss_cost_eur(rates[False], critical=False),
        },
        "monitoring_capacity": {
            regime: hypotheses.monitoring_capacity(regime) for regime in ("manual", "automated")
        },
        "decision": "human: the score proposes, the buyer decides and motivates",
    }


def _metadata(name, path, model_params, inputs, X, data_manifest, scores, extra) -> dict:
    return {
        "name": name,
        "sha256": sha256(path),
        "inputs": inputs,
        "training_rows": len(X),
        "data": {
            "version": data_manifest["version"],
            "files": {k: v["sha256"] for k, v in data_manifest["files"].items()},
        },
        "model": model_params,
        "cv": {m: [float(scores[m].mean()), float(scores[m].std())] for m in scores.columns},
        "random_seed": get_settings().random_seed,
        "versions": {p: version(p) for p in ("scikit-learn", "pandas", "numpy", "joblib")},
        "transfer_learning": "not applicable: tabular data of this panel, no pretrained model",
        **extra,
    }


def save_final(features: pd.DataFrame, outcomes: pd.DataFrame, data_manifest: dict) -> dict:
    """Refit both models on the training set and write them with their metadata."""
    from risque_fournisseur.preparation import make_inputs

    train = outcomes["split"] == "train"
    X = make_inputs(features[train])
    splits = cv_splits(outcomes.loc[train, "cv_fold"])
    audit_share = get_settings().hypotheses.audits_per_year.central / len(features)
    saved = {}
    for name, pipeline, target in (
        (RISK, retained_pipeline(), "risque_defaut"),
        (DELAY, delay_pipeline(), TARGET),
    ):
        y = outcomes.loc[train, target]
        out = get_model_dir(name)
        out.mkdir(parents=True, exist_ok=True)
        path = out / "model.joblib"
        # the cost of this very fit travels with the model: the model card quotes it (P4.20).
        # A first, unmeasured fit loads the libraries and starts CodeCarbon: measured, it cost five
        # times the time and five hundred times the energy of the next ones (2026-10-30).
        with measure(f"warm-up · {name}"):
            clone(pipeline).fit(X, y)
        with measure(f"final refit · {name}") as cost:
            fitted = pipeline.fit(X, y)
        started = perf_counter()
        fitted.predict_proba(X) if name == RISK else fitted.predict(X)
        scoring_seconds = perf_counter() - started
        joblib.dump(fitted, path)
        if name == RISK:
            scores = cv_scores(retained_pipeline(), X, y, splits, audit_share)
            used = [c for c in INPUTS if c not in DROPPED_ENRICHMENT + DROPPED_DECOYS]
            params = {"family": "logistic_regression", "C": C, "penalty": "l1", "weights": None}
            extra = {
                "target": target,
                "output": "probability of risk (calibrated, P4.11)",
                "decision_rule": decision_rule(features, outcomes),
            }
        else:
            scores = regression_scores(delay_pipeline(), X, y, splits)
            used = [c for c in INPUTS if c not in DROPPED_FOR_DELAY]
            params = {"family": "ridge", "alpha": RETAINED_ALPHA}
            extra = {
                "target": target,
                "output": "expected delivery time (days)",
                "bounds_days": list(DELAY_BOUNDS),
            }
        extra["cost"] = asdict(cost) | {"scoring_seconds": scoring_seconds, "scored_rows": len(X)}
        metadata = _metadata(name, path, params, used, X, data_manifest, scores, extra)
        (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        if name == RISK:
            factors.write_reference(out, factors.build_reference(fitted, X, metadata["sha256"]))
        saved[name] = metadata
    return saved


def save_reference(features: pd.DataFrame, outcomes: pd.DataFrame) -> dict:
    """Write the factor reference of the saved risk model from its training set (no refit)."""
    from risque_fournisseur.preparation import make_inputs

    pipeline, metadata = load_final(RISK)
    X = make_inputs(features[outcomes["split"] == "train"])
    reference = factors.build_reference(pipeline, X, metadata["sha256"])
    factors.write_reference(get_model_dir(RISK), reference)
    return reference


def load_final(name: str) -> tuple[Pipeline, dict]:
    """A saved final model and its metadata, after checking the hash."""
    out = get_model_dir(name)
    metadata = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    if sha256(out / "model.joblib") != metadata["sha256"]:
        raise ValueError(f"{name}/model.joblib: SHA-256 differs from metadata.json")
    return joblib.load(out / "model.joblib"), metadata


def register(name: str, example: pd.DataFrame) -> str:
    """Register a saved model under the alias ``champion``; reuse the version of the same file."""
    from risque_fournisseur.tracking import get_mlflow, use_experiment

    mlflow = get_mlflow()
    client = mlflow.MlflowClient()
    model, metadata = load_final(name)
    registered = REGISTERED[name]
    reused = None
    if client.search_registered_models(f"name = '{registered}'"):
        for existing in client.search_model_versions(f"name = '{registered}'"):
            if existing.tags.get("sha256") == metadata["sha256"]:
                reused = existing.version
    if reused is None:
        use_experiment("classification" if name == RISK else "regression")
        with mlflow.start_run(run_name=f"p4-19 final {name}"):
            mlflow.log_params({"model": name, "sha256": metadata["sha256"]})
            info = mlflow.sklearn.log_model(
                model,
                name="model",
                input_example=example,
                registered_model_name=registered,
                pyfunc_predict_fn="predict_proba" if name == RISK else "predict",
                # skops refuses the classes of the preparation; loaded only by our own API, from
                # our own registry: the same trust as the joblib file (security review, phase 5)
                serialization_format="cloudpickle",
            )
        reused = str(info.registered_model_version)
        tags = {"sha256": metadata["sha256"], "data": metadata["data"]["version"]}
        rule = metadata.get("decision_rule") or {"bounds_days": metadata["bounds_days"]}
        tags["rule"] = json.dumps(rule)[:5000]
        for key, value in tags.items():
            client.set_model_version_tag(registered, reused, key, value)
    client.set_registered_model_alias(registered, ALIAS, reused)
    return reused


def registry_overview(engine=None) -> pd.DataFrame:
    """Registered versions of both models, the alias they carry and their file hash."""
    from risque_fournisseur.tracking import get_mlflow

    client = get_mlflow().MlflowClient()
    rows = []
    for registered in REGISTERED.values():
        aliases = client.get_registered_model(registered).aliases
        for found in client.search_model_versions(f"name = '{registered}'"):
            rows.append(
                {
                    "model": registered,
                    "version": int(found.version),
                    "alias": ",".join(a for a, v in aliases.items() if v == found.version),
                    "sha256": found.tags.get("sha256", "")[:12],
                    "data": found.tags.get("data", ""),
                }
            )
    return pd.DataFrame(rows).sort_values(["model", "version"]).reset_index(drop=True)


if __name__ == "__main__":
    import sys

    from risque_fournisseur.gold.export import MANIFEST, load_gold
    from risque_fournisseur.paths import get_gold_dir

    features, outcomes = load_gold("gold_v2")
    if "--reference" in sys.argv:
        written = save_reference(features, outcomes)
        print(
            f"{RISK}: reference from {written['training_rows']} rows, sha256 "
            f"{written['model_sha256'][:12]}"
        )
    elif "--register" in sys.argv:
        from risque_fournisseur.preparation import make_inputs

        example = make_inputs(features[outcomes["split"] == "train"]).head(5)
        for name in (RISK, DELAY):
            print(f"{REGISTERED[name]} version {register(name, example)} -> alias {ALIAS}")
    else:
        manifest = json.loads((get_gold_dir("gold_v2") / MANIFEST).read_text(encoding="utf-8"))
        for name, saved in save_final(features, outcomes, manifest).items():
            print(f"{name}: {saved['training_rows']} rows, sha256 {saved['sha256'][:12]}")
