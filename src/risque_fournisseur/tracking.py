"""Experiment tracking with the MLflow server of the stack (plans/006).

``mlflow`` is an optional dependency (extra ``stack``) and is imported inside the functions only:
the offline notebook, replayed by the jury without the stack, never needs it. One experiment per
question asked to the data; one run per measured answer.
"""

import os

import pandas as pd
from sqlalchemy import Engine

from risque_fournisseur.config import get_settings

EXPERIMENTS = {
    "classification": "risque_defaut",
    "regression": "delai_livraison",
    "smoke": "infra_smoke",
}


def get_mlflow():
    """The ``mlflow`` module, pointed at the tracking server of the stack."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")  # a hint printed at each import
    import mlflow

    mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
    return mlflow


# Without it the MLflow 3 interface may open an experiment in its GenAI view, which shows no runs.
EXPERIMENT_KIND = ("mlflow.experimentKind", "custom_model_development")


def use_experiment(key: str):
    """Select (create if needed) the experiment of a question, tagged as model development."""
    mlflow = get_mlflow()
    experiment = mlflow.set_experiment(EXPERIMENTS[key])
    mlflow.MlflowClient().set_experiment_tag(experiment.experiment_id, *EXPERIMENT_KIND)
    return experiment


def smoke_run() -> dict:
    """One test run (parameter, metric, artifact) in the smoke experiment; returns where it went."""
    mlflow = get_mlflow()
    use_experiment("smoke")
    with mlflow.start_run(run_name="p4-01-smoke") as run:
        mlflow.set_tags({"stage": "smoke", "step": "P4.01"})
        mlflow.log_param("purpose", "check the tracking server and the artifact store")
        mlflow.log_metric("reached", 1.0)
        mlflow.log_text("tracking server reachable\n", "smoke/readme.txt")
    return {
        "run_id": run.info.run_id,
        "tracking_uri": mlflow.get_tracking_uri(),
        "artifact_uri": run.info.artifact_uri,
    }


def experiments_overview(engine: Engine | None = None) -> pd.DataFrame:
    """Each experiment of the server with its number of runs and its artifact location."""
    mlflow = get_mlflow()
    rows = []
    for experiment in mlflow.search_experiments(order_by=["name"]):
        runs = mlflow.search_runs([experiment.experiment_id], output_format="list")
        rows.append(
            {
                "experiment": experiment.name,
                "runs": len(runs),
                "artifact_location": experiment.artifact_location,
            }
        )
    return pd.DataFrame(rows)


def log_cv_run(
    run_name: str, params: dict, scores: pd.DataFrame, tags: dict, experiment_key="classification"
) -> str | None:
    """Log one cross-validated answer (parameters, mean and spread of each measure) in stack mode.

    Offline, nothing is logged and ``mlflow`` is not imported: the training is identical.
    """
    if get_settings().notebook_mode != "stack":
        return None
    mlflow = get_mlflow()
    experiment = use_experiment(experiment_key)
    metrics = {}
    for name in scores.columns:
        metrics[f"cv_{name}_mean"] = float(scores[name].mean())
        metrics[f"cv_{name}_std"] = float(scores[name].std())
    # replaying the notebook must not duplicate a run: same name, parameters and scores -> reuse it
    for previous in mlflow.search_runs([experiment.experiment_id], output_format="list"):
        if (
            previous.info.run_name == run_name
            and previous.data.params == {k: str(v) for k, v in params.items()}
            and previous.data.metrics == metrics
        ):
            return previous.info.run_id
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(tags)
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.log_text(scores.to_csv(), "cv_scores_by_fold.csv")
    return run.info.run_id


def log_search(
    family: str,
    search,
    space: dict,
    method: str,
    tags: dict,
    experiment_key: str = "classification",
    measure: str = "pr_auc",
    run_prefix: str = "p4-09",
) -> str | None:
    """Log one search in stack mode: a parent run (budget, space, best) and one nested run per
    candidate. A replay with the same results reuses the parent run instead of duplicating it.

    scikit-learn maximises its score: an error (``measure="mae"``) is stored negated, so it is
    logged with its sign flipped back, in the unit of the measure.
    """
    if get_settings().notebook_mode != "stack":
        return None
    mlflow = get_mlflow()
    experiment = use_experiment(experiment_key)
    results = pd.DataFrame(search.cv_results_)
    folds = sorted(k for k in results if k.startswith("split") and k.endswith("_test_score"))
    sign = -1.0 if measure == "mae" else 1.0
    best = int(results["mean_test_score"].idxmax())
    metrics = {
        f"best_cv_{measure}_mean": sign * float(results.loc[best, "mean_test_score"]),
        f"best_cv_{measure}_std": float(results.loc[best, folds].std(ddof=1)),
        "candidates": float(len(results)),
    }
    run_name = f"{run_prefix} search {family}"
    for previous in mlflow.search_runs([experiment.experiment_id], output_format="list"):
        if previous.info.run_name == run_name and previous.data.metrics == metrics:
            return previous.info.run_id
    with mlflow.start_run(run_name=run_name) as parent:
        mlflow.set_tags(tags | {"family": family, "method": method})
        mlflow.log_params({"budget": len(results), "space": str(space)[:500], "scoring": measure})
        mlflow.log_metrics(metrics)
        mlflow.log_text(results.drop(columns="params").to_csv(), "cv_results.csv")
        for i, row in results.iterrows():
            with mlflow.start_run(run_name=f"{family} candidate {i:02d}", nested=True):
                mlflow.log_params({k.removeprefix("model__"): v for k, v in row["params"].items()})
                mlflow.log_metrics(
                    {
                        f"cv_{measure}_mean": sign * float(row["mean_test_score"]),
                        f"cv_{measure}_std": float(row[folds].std(ddof=1)),
                        f"train_{measure}_mean": sign * float(row["mean_train_score"]),
                    }
                )
    return parent.info.run_id


SCORE_METRICS = ("cv_pr_auc", "best_cv_pr_auc", "cv_mae", "best_cv_mae")


def logged_scores(engine=None) -> pd.DataFrame:
    """Mean and spread of the score of every parent run of the two model experiments.

    One row per run name, the most recent kept: the version table of section 9.10 is compared to
    it. ``engine`` is unused: the signature of an illustrative query (``notebook.requires_stack``).
    """
    mlflow = get_mlflow()
    rows = {}
    for key in ("classification", "regression"):
        experiment = mlflow.get_experiment_by_name(EXPERIMENTS[key])
        if experiment is None:
            continue
        runs = mlflow.search_runs([experiment.experiment_id], output_format="list")
        for run in sorted(runs, key=lambda r: r.info.start_time):  # the latest wins
            if run.data.tags.get("mlflow.parentRunId"):
                continue
            for metric in SCORE_METRICS:
                if f"{metric}_mean" in run.data.metrics:
                    rows[run.info.run_name] = {
                        "experiment": EXPERIMENTS[key],
                        "mean": run.data.metrics[f"{metric}_mean"],
                        "std": run.data.metrics[f"{metric}_std"],
                    }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("run")


if __name__ == "__main__":
    for key, value in smoke_run().items():
        print(f"{key:13s} {value}")
