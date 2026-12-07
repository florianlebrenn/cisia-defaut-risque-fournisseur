"""Build the gold layer from the silver tables (plans/004_gold_dataset.md).

The features are computed by ``features.gold_features``, the very function the notebook uses on the
CSV files, so that the base and the notebook cannot drift apart. Before anything is written, the
validation gate runs; every check is logged in ``gold.gold_data_quality`` and a failed check stops
the build. The train / test assignment (``split``) is never written here: it is set once, at the
start of the modelling, and a rebuild must not erase it.
"""

import math
from datetime import UTC, datetime
from uuid import uuid4

import numpy as np
import pandas as pd
from sqlalchemy import Engine, insert, text

from risque_fournisseur.dates import weekday_fr
from risque_fournisseur.db import get_engine
from risque_fournisseur.db.models import (
    GoldDataQuality,
    GoldSupplierFeatures,
    GoldSupplierOutcomes,
)
from risque_fournisseur.db.write import write_tables
from risque_fournisseur.features import FORBIDDEN_FEATURES, gold_features
from risque_fournisseur.silver.frame import as_analysis_types

FEATURE_VERSION = "gold v1"
SPLIT_COLUMNS = ("split", "cv_fold")  # written once by gold/split.py, never by a build
AUDIT_COLUMNS = ("feature_version", "gold_processed_at")
FEATURE_COLUMNS = tuple(
    c for c in GoldSupplierFeatures.__table__.columns.keys() if c not in AUDIT_COLUMNS
)
OUTCOME_COLUMNS = tuple(
    c
    for c in GoldSupplierOutcomes.__table__.columns.keys()
    if c not in AUDIT_COLUMNS and c not in SPLIT_COLUMNS
)


class GateFailed(RuntimeError):
    """A check of the validation gate failed: nothing was written."""


def read_silver(engine: Engine) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(suppliers known at the review, outcomes, referential) as analysis frames."""
    with engine.connect() as connection:
        known = pd.read_sql(text("SELECT * FROM silver.silver_supplier"), connection)
        outcomes = pd.read_sql(text("SELECT * FROM silver.silver_supplier_outcome"), connection)
        categories = pd.read_sql(text("SELECT * FROM silver.silver_purchase_category"), connection)
    known = as_analysis_types(known.set_index("fournisseur_key").sort_index())
    outcomes = as_analysis_types(outcomes.set_index("fournisseur_key").sort_index())
    categories = as_analysis_types(categories.set_index("categorie_achat"))
    return known, outcomes, categories


def make_frames(known, outcomes, categories) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = gold_features(known, categories)
    features["jour_referencement"] = features["date_referencement"].dt.date.map(weekday_fr)
    features = features.reset_index()[list(FEATURE_COLUMNS)]
    # The working frame carries silver metadata (confidence score...); what matters is what the
    # features table receives.
    leaked = (set(FORBIDDEN_FEATURES) - {"fournisseur_key"}) & set(features.columns)
    if leaked:
        raise GateFailed(f"forbidden columns reached the features: {sorted(leaked)}")
    result = outcomes.join(known[["confidence_score"]]).reset_index()[list(OUTCOME_COLUMNS)]
    return features, result


def gate(features: pd.DataFrame, outcomes: pd.DataFrame, silver_rows: int) -> list[dict]:
    """The validation gate (P2.16): each check with its expected and observed value."""
    numbers = features.select_dtypes("number")
    checks = [
        ("features rows = silver rows", silver_rows, len(features)),
        ("outcomes rows = silver rows", silver_rows, len(outcomes)),
        (
            "same keys in both tables",
            True,
            bool(set(features["fournisseur_key"]) == set(outcomes["fournisseur_key"])),
        ),
        (
            "forbidden columns in features",
            0,
            len((set(FORBIDDEN_FEATURES) - {"fournisseur_key"}) & set(features.columns)),
        ),
        ("infinite values", 0, int(np.isinf(numbers.to_numpy(dtype=float)).sum())),
        ("ratio_volume_ca above 1", 0, int((features["ratio_volume_ca"] > 1).sum())),
    ]
    now = datetime.now(UTC)
    return [
        {
            "check_name": name,
            "expected": str(expected),
            "observed": str(observed),
            "status": "pass" if expected == observed else "fail",
            "checked_at": now,
        }
        for name, expected, observed in checks
    ]


def _records(frame: pd.DataFrame, audit: dict) -> list[dict]:
    """DataFrame rows as dicts for the database: NaN becomes None, numpy scalars become Python."""
    records = []
    for row in frame.to_dict("records"):
        clean = {}
        for column, value in row.items():
            if isinstance(value, float) and math.isnan(value):
                value = None
            elif isinstance(value, np.generic):
                value = value.item()
            clean[column] = value
        records.append(clean | audit)
    return records


def build_gold(engine: Engine | None = None) -> dict[str, dict]:
    engine = engine or get_engine()
    known, outcomes, categories = read_silver(engine)
    features, results = make_frames(known, outcomes, categories)
    checks = gate(features, results, silver_rows=len(known))
    run_id = uuid4()
    with engine.begin() as connection:
        connection.execute(
            insert(GoldDataQuality.__table__), [check | {"run_id": run_id} for check in checks]
        )
    failed = [c["check_name"] for c in checks if c["status"] == "fail"]
    if failed:
        raise GateFailed(f"validation gate failed, nothing written: {failed}")
    audit = {"feature_version": FEATURE_VERSION, "gold_processed_at": datetime.now(UTC)}
    plan = [
        (GoldSupplierFeatures, _records(features, audit), ("fournisseur_key",), len(known), 0),
        (
            GoldSupplierOutcomes,
            _records(results, audit),
            ("fournisseur_key",),
            len(known),
            0,
            SPLIT_COLUMNS,
        ),
    ]
    return write_tables(engine, plan, f"silver:{len(known)} suppliers", FEATURE_VERSION)


if __name__ == "__main__":
    for table_name, table_counts in build_gold().items():
        print(f"{table_name:36s} {table_counts}")
