"""Scoring of the whole panel at each review: ingest -> validate -> predict -> store -> publish.

Plans/023 (P5.07, P5.08). The panel is scored at the rhythm of the panel review (annual, H4), not in
real time. Only ``store`` touches an external resource, so only it retries, and only on a transient
database error; every other failure is a bug or bad data and fails at once. Writing is an UPSERT on
the natural key (supplier, review date): replaying a run updates rows, it never duplicates them.
Plan 030: the same transaction also appends every prediction of the execution to
``scoring.prediction`` (append-only, under a new ``run_id``), so the prediction a buyer acted on is
never overwritten by a replay or a rollback.
The database URL comes from the settings (``RF_DB_*``), never from a parameter: parameters are
logged.

    make flow-score                      # local run, temporary Prefect server (profile ephemeral)
"""

import json
import uuid
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
from prefect import flow, get_run_logger, task
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from risque_fournisseur.config import find_project_root, get_settings
from risque_fournisseur.db.session import get_engine
from risque_fournisseur.gold.export import load_gold
from risque_fournisseur.predict import (
    INPUTS,
    MEASURES,
    DelayEstimator,
    Scorer,
    audit_cutoff,
    panel_summary,
    suppliers_from_features,
)

COLUMNS = (
    "fournisseur_key",
    "review_date",
    "probability",
    "criticite",
    "expected_loss_eur",
    "rank",
    "measure",
    "model_sha256",
    "scored_at",
)
UPDATED = [c for c in COLUMNS if c not in ("fournisseur_key", "review_date")]
UPSERT = text(
    f"INSERT INTO scoring.panel_score ({', '.join(COLUMNS)}) "
    f"VALUES ({', '.join(':' + c for c in COLUMNS)}) "
    "ON CONFLICT (fournisseur_key, review_date) DO UPDATE SET "
    + ", ".join(f"{c} = excluded.{c}" for c in UPDATED)  # created_at keeps the first write
)
PREDICTION_COLUMNS = (
    "run_id",
    "fournisseur_key",
    "review_date",
    "gold_version",
    "probability",
    "criticite",
    "expected_loss_eur",
    "rank",
    "measure",
    "audit_cutoff_eur",
    "monitoring_cutoff_eur",
    "expected_delay_days",
    "risk_model_sha256",
    "delay_model_sha256",
    "scored_at",
)
APPEND = text(
    f"INSERT INTO scoring.prediction ({', '.join(PREDICTION_COLUMNS)}) "
    f"VALUES ({', '.join(':' + c for c in PREDICTION_COLUMNS)})"
)


def transient_only(task, task_run, state) -> bool:
    """Retry a database that is momentarily unreachable; never a deterministic error."""
    try:
        state.result()
    except OperationalError:
        return True
    except Exception:
        return False
    return False


@task
def ingest(gold: str) -> pd.DataFrame:
    """The panel of the review: the gold export, its hashes checked against the manifest."""
    features, _ = load_gold(gold)
    get_run_logger().info("ingest: %d suppliers read from %s", len(features), gold)
    return features[list(INPUTS)]


@task
def validate(features: pd.DataFrame) -> pd.DataFrame:
    """Every supplier must fit the contract of the model; one that does not stops the run."""
    valid = len(suppliers_from_features(features))
    get_run_logger().info("validate: %d / %d suppliers within the contract", valid, len(features))
    return features


@task
def predict(features: pd.DataFrame, regime: str) -> tuple[pd.DataFrame, dict]:
    """Probability, expected loss, rank, proposed measure and delay, with the API's modules."""
    scorer, delay = Scorer.load(), DelayEstimator.load()
    panel = scorer.score_panel(features, regime=regime)
    panel["expected_delay_days"] = delay.days(suppliers_from_features(features))
    counts = panel["measure"].value_counts().to_dict()
    get_run_logger().info("predict: %s (model %s)", counts, scorer.model["sha256"][:12])
    return panel, {"risk": scorer.model, "delay": delay.model}


@task(retries=2, retry_delay_seconds=1, retry_condition_fn=transient_only)
def store(panel: pd.DataFrame, review_date: date, models: dict, gold: str) -> int:
    """UPSERT one row per supplier and review date, and append the execution, in one transaction."""
    scored_at, run_id, model = datetime.now(UTC), uuid.uuid4().hex, models["risk"]
    monitored = panel.loc[panel["measure"] == MEASURES[1], "expected_loss_eur"]
    cutoffs = {
        "audit_cutoff_eur": audit_cutoff(panel),
        "monitoring_cutoff_eur": float(monitored.min()) if len(monitored) else None,
    }
    rows = [
        {
            "fournisseur_key": key,
            "review_date": review_date,
            # by name: row.rank would be the pandas method, not the column
            "probability": float(row["probability"]),
            "criticite": row["criticite"],
            "expected_loss_eur": float(row["expected_loss_eur"]),
            "rank": int(row["rank"]),
            "measure": row["measure"],
            "model_sha256": model["sha256"],
            "scored_at": scored_at,
        }
        for key, row in panel.iterrows()
    ]
    executions = [
        row
        | cutoffs
        | {
            "run_id": run_id,
            "gold_version": gold,
            "expected_delay_days": float(panel.at[row["fournisseur_key"], "expected_delay_days"]),
            "risk_model_sha256": model["sha256"],
            "delay_model_sha256": models["delay"]["sha256"],
        }
        for row in rows
    ]
    for row in executions:
        del row["model_sha256"]
    with get_engine().begin() as connection:
        connection.execute(UPSERT, rows)
        connection.execute(APPEND, executions)
    get_run_logger().info(
        "store: %d rows upserted, execution %s appended, review of %s",
        len(rows),
        run_id[:8],
        review_date,
    )
    return len(rows)


@task
def publish(panel: pd.DataFrame, model: dict, gold: str, regime: str, path: Path) -> Path:
    """The cut-offs read by the API: no identifier inside."""
    path.parent.mkdir(parents=True, exist_ok=True)
    facts = panel_summary(panel, model, gold, regime)
    path.write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    get_run_logger().info("publish: audit cut-off %.0f EUR", facts["audit_cutoff_eur"])
    return path


def _run_name() -> str:
    return f"panel-review-{datetime.now(UTC):%Y%m%d-%H%M%S}"


@flow(name="panel-scoring", flow_run_name=_run_name)
def score_panel_flow(
    gold: str = "gold_v2",
    review_date: date | None = None,
    regime: str = "manual",
    summary: str | None = None,
) -> int:
    """Score the panel of one review and publish its cut-offs; returns the rows written."""
    review_date = review_date or date.today()
    path = Path(summary) if summary else find_project_root() / get_settings().panel_summary_path
    features = validate(ingest(gold))
    panel, models = predict(features, regime)
    written = store(panel, review_date, models, gold)
    publish(panel, models["risk"], gold, regime, path)
    return written


if __name__ == "__main__":
    score_panel_flow()
