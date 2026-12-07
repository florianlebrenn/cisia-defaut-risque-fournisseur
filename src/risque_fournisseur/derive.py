"""Derived bronze columns: a separate, replayable pass, never run at ingestion.

Each derived column applies a versioned rule to raw text columns of the same row. A value that
cannot be derived becomes NULL and is counted, never rejected. Re-running the pass writes the same
values (idempotent). Every run of every column is logged in ``ops.derivation_run``.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from uuid import uuid4

from sqlalchemy import Engine, bindparam, insert, select, update

from risque_fournisseur.categories import (
    COMMENT_THEMES,
    REFERENTIAL_CATALOGUES,
    SUPPLIER_CATALOGUES,
)
from risque_fournisseur.config import get_settings
from risque_fournisseur.dates import parse_date
from risque_fournisseur.db import get_engine
from risque_fournisseur.db.models import (
    BronzePurchaseCategory,
    BronzeSupplier,
    BronzeSupplierSample,
    DerivationRun,
)


@dataclass(frozen=True)
class Derivation:
    target: str
    source: str
    rule: Callable[[str], object]
    rule_version: str


def tenure_years(raw_date: str) -> Decimal | None:
    """Years between the referencing date and the extraction date (ambiguity A10)."""
    referenced = parse_date(raw_date)
    if referenced is None:
        return None
    days = (get_settings().extraction_date - referenced).days
    return Decimal(days / 365.25).quantize(Decimal("0.01"))


def _code(catalogue) -> Derivation:
    return Derivation(
        target=f"{catalogue.column}_code",
        source=catalogue.column,
        rule=catalogue.encode,
        rule_version=f"catalogue {catalogue.version}",
    )


SUPPLIER_DERIVATIONS = (
    Derivation("date_referencement_on", "date_referencement", parse_date, "dates v1"),
    Derivation(
        "anciennete_calculee_ans", "date_referencement", tenure_years, "tenure v1 (2025-06-30)"
    ),
    *(_code(catalogue) for catalogue in SUPPLIER_CATALOGUES.values()),
    Derivation(
        "commentaire_theme_code",
        "commentaire_acheteur",
        COMMENT_THEMES.encode,
        f"catalogue {COMMENT_THEMES.version}",
    ),
)
PURCHASE_CATEGORY_DERIVATIONS = tuple(_code(c) for c in REFERENTIAL_CATALOGUES.values())

PASSES = {
    BronzeSupplier: SUPPLIER_DERIVATIONS,
    BronzeSupplierSample: SUPPLIER_DERIVATIONS,
    BronzePurchaseCategory: PURCHASE_CATEGORY_DERIVATIONS,
}


def derive_table(model: type, derivations, engine: Engine | None = None) -> dict[str, dict]:
    """Fill the derived columns of every row of one bronze table; return counts per column."""
    engine = engine or get_engine()
    table, runs = model.__table__, DerivationRun.__table__
    run_ids = {d.target: uuid4() for d in derivations}
    with engine.begin() as connection:
        connection.execute(
            insert(runs),
            [
                {
                    "run_id": run_ids[d.target],
                    "target_table": table.fullname,
                    "target_column": d.target,
                    "source_columns": d.source,
                    "rule_version": d.rule_version,
                    "status": "running",
                }
                for d in derivations
            ],
        )
    try:
        with engine.begin() as connection:
            sources = sorted({d.source for d in derivations})
            rows = connection.execute(select(table.c.id, *(table.c[s] for s in sources))).all()
            updates = [
                {"b_id": row.id}
                | {f"b_{d.target}": d.rule(getattr(row, d.source)) for d in derivations}
                for row in rows
            ]
            if updates:
                statement = (
                    update(table)
                    .where(table.c.id == bindparam("b_id"))
                    .values({d.target: bindparam(f"b_{d.target}") for d in derivations})
                )
                connection.execute(statement, updates)
            counts = {}
            for d in derivations:
                filled = sum(u[f"b_{d.target}"] is not None for u in updates)
                counts[d.target] = {
                    "rows_scanned": len(updates),
                    "rows_filled": filled,
                    "rows_null": len(updates) - filled,
                }
                connection.execute(
                    update(runs)
                    .where(runs.c.run_id == run_ids[d.target])
                    .values(status="succeeded", finished_at=datetime.now(UTC), **counts[d.target])
                )
    except Exception as error:
        with engine.begin() as connection:
            connection.execute(
                update(runs)
                .where(runs.c.run_id.in_(run_ids.values()))
                .values(status="failed", finished_at=datetime.now(UTC), error_message=str(error))
            )
        raise
    return counts


def derive_all(engine: Engine | None = None) -> dict[str, dict]:
    return {
        model.__table__.fullname: derive_table(model, derivations, engine)
        for model, derivations in PASSES.items()
    }


if __name__ == "__main__":
    for table_name, columns in derive_all().items():
        print(table_name)
        for column, counts in columns.items():
            print(
                f"  {column:26s} filled {counts['rows_filled']:5d}  null {counts['rows_null']:5d}"
            )
