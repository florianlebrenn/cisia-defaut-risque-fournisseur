"""Idempotent writes shared by the silver and gold builds, each write logged in ``ops``.

``upsert`` rewrites a row only when a value differs, so a second run writes nothing. Two kinds of
columns are left out of the comparison: the processing timestamp (any column named
``*_processed_at``, new on every run) and the columns listed in ``keep``, which a rebuild must never
overwrite (the train / test assignment, set once at the start of the modelling).
"""

from collections.abc import Iterable
from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import Connection, Engine, insert, or_, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from risque_fournisseur.db.models import TransformationRun

CHUNK = 500  # rows per INSERT: keeps every statement far below the 65 535 parameters limit


def upsert(
    connection: Connection,
    model: type,
    rows: list[dict],
    key: Iterable[str],
    keep: Iterable[str] = (),
) -> int:
    """INSERT ... ON CONFLICT DO UPDATE only when a value differs; return the rows written."""
    table = model.__table__
    key, keep = tuple(key), set(keep)
    if keep & set(rows[0]):
        raise ValueError(f"columns {sorted(keep & set(rows[0]))} must not be written by a build")
    updated = [c for c in rows[0] if c not in key]
    compared = [c for c in updated if not c.endswith("_processed_at")]
    written = 0
    for start in range(0, len(rows), CHUNK):
        statement = pg_insert(table).values(rows[start : start + CHUNK])
        statement = statement.on_conflict_do_update(
            index_elements=list(key),
            set_={c: statement.excluded[c] for c in updated},
            where=or_(*(table.c[c].is_distinct_from(statement.excluded[c]) for c in compared)),
        )
        # rowcount is -1 for this statement with psycopg; RETURNING lists exactly the rows
        # inserted or updated (a row skipped by the WHERE clause is not returned).
        returned = connection.execute(statement.returning(table.c[key[0]])).all()
        written += len(returned)
    return written


def log_failed(
    engine: Engine, targets: Iterable[type], source_batch_ids: str, version: str, message: str
) -> None:
    """Record a build stopped before writing: one failed run per target table, nothing written."""
    pipeline_run_id, now = uuid4(), datetime.now(UTC)
    with engine.begin() as connection:
        connection.execute(
            insert(TransformationRun.__table__),
            [
                {
                    "run_id": uuid4(),
                    "pipeline_run_id": pipeline_run_id,
                    "target_table": model.__table__.fullname,
                    "source_batch_ids": source_batch_ids,
                    "transformation_version": version,
                    "status": "failed",
                    "error_message": message,
                    "finished_at": now,
                }
                for model in targets
            ],
        )


def write_tables(
    engine: Engine, plan: list, source_batch_ids: str, version: str
) -> dict[str, dict]:
    """Write each (model, rows, key, rows_read, rows_quarantined[, keep]) of ``plan`` in its own
    transaction, logging one run per table in ``ops.transformation_run``."""
    runs = TransformationRun.__table__
    pipeline_run_id = uuid4()
    run_ids = {step[0]: uuid4() for step in plan}
    with engine.begin() as connection:
        connection.execute(
            insert(runs),
            [
                {
                    "run_id": run_ids[step[0]],
                    "pipeline_run_id": pipeline_run_id,
                    "target_table": step[0].__table__.fullname,
                    "source_batch_ids": source_batch_ids,
                    "transformation_version": version,
                    "status": "running",
                }
                for step in plan
            ],
        )
    counts: dict[str, dict] = {}
    try:
        for model, rows, key, rows_read, quarantined, *rest in plan:
            keep = rest[0] if rest else ()
            with engine.begin() as connection:
                written = upsert(connection, model, rows, key, keep) if rows else 0
                counts[model.__table__.fullname] = {
                    "rows_read": rows_read,
                    "rows_written": written,
                    "rows_unchanged": len(rows) - written,
                    "rows_quarantined": quarantined,
                }
                connection.execute(
                    update(runs)
                    .where(runs.c.run_id == run_ids[model])
                    .values(
                        status="succeeded",
                        finished_at=datetime.now(UTC),
                        **counts[model.__table__.fullname],
                    )
                )
    except Exception as error:
        with engine.begin() as connection:
            connection.execute(
                update(runs)
                .where(runs.c.pipeline_run_id == pipeline_run_id, runs.c.status == "running")
                .values(status="failed", finished_at=datetime.now(UTC), error_message=str(error))
            )
        raise
    return counts
