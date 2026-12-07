"""Bronze ingestion: copy each source CSV as-is, one batch per run, append-only.

The ``csv`` module is used on purpose: unlike pandas, it converts nothing (``'3,2'`` stays text,
an empty cell stays ``''``). All rows of a file are written in a single transaction: a failure
leaves no partial batch, and the batch is then recorded as ``failed``.
"""

import csv
import hashlib
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

from sqlalchemy import Engine, func, insert, select, update

from risque_fournisseur.db import get_engine
from risque_fournisseur.db.models import SOURCES, IngestionBatch
from risque_fournisseur.paths import get_data_dir

CHUNK_SIZE = 1_000


def source_columns(model: type) -> list[str]:
    """Source columns of a bronze model, in CSV order, as declared by the model."""
    return list(model.__source_columns__)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path: Path, expected_header: list[str]) -> Iterator[dict]:
    """Yield one dict per data line: raw text values plus line number and hash of the raw line.

    Line numbers count the header as 1. Raises ``ValueError`` on a header mismatch or on a line
    whose field count differs from the header.
    """
    with path.open(encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader([next(handle)]))
        if header != expected_header:
            raise ValueError(f"{path.name}: header does not match the bronze table")
        for line_number, raw_line in enumerate(handle, start=2):
            fields = next(csv.reader([raw_line]))
            if len(fields) != len(header):
                raise ValueError(
                    f"{path.name}:{line_number}: {len(fields)} fields, expected {len(header)}"
                )
            record = dict(zip(header, fields, strict=True))
            record["source_row_number"] = line_number
            record["record_hash"] = hashlib.sha256(raw_line.rstrip("\r\n").encode()).hexdigest()
            yield record


def ingest_file(path: Path, model: type, engine: Engine | None = None) -> UUID:
    """Load one CSV into its bronze table as a new batch; return the batch id."""
    engine = engine or get_engine()
    batch_id = uuid4()
    batches = IngestionBatch.__table__
    with engine.begin() as connection:
        connection.execute(
            insert(batches).values(
                batch_id=batch_id,
                source_file=path.name,
                source_sha256=file_sha256(path),
                target_table=model.__table__.fullname,
                status="running",
            )
        )
    rows_read = 0
    try:
        with engine.begin() as connection:
            chunk: list[dict] = []
            for record in read_rows(path, source_columns(model)):
                chunk.append(record | {"batch_id": batch_id, "source_file": path.name})
                rows_read += 1
                if len(chunk) == CHUNK_SIZE:
                    connection.execute(insert(model.__table__), chunk)
                    chunk = []
            if chunk:
                connection.execute(insert(model.__table__), chunk)
            written = connection.execute(
                select(func.count()).where(model.__table__.c.batch_id == batch_id)
            ).scalar_one()
            connection.execute(
                update(batches)
                .where(batches.c.batch_id == batch_id)
                .values(
                    status="succeeded",
                    rows_read=rows_read,
                    rows_written=written,
                    finished_at=datetime.now(UTC),
                )
            )
    except Exception:
        with engine.begin() as connection:
            connection.execute(
                update(batches)
                .where(batches.c.batch_id == batch_id)
                .values(
                    status="failed",
                    rows_read=rows_read,
                    rows_written=0,
                    finished_at=datetime.now(UTC),
                )
            )
        raise
    return batch_id


def latest_batch_id(target_table: str, engine: Engine | None = None) -> UUID | None:
    """The most recent successful batch of a bronze table: every bronze read filters on it."""
    engine = engine or get_engine()
    batches = IngestionBatch.__table__
    query = (
        select(batches.c.batch_id)
        .where(batches.c.target_table == target_table, batches.c.status == "succeeded")
        .order_by(batches.c.started_at.desc())
        .limit(1)
    )
    with engine.connect() as connection:
        return connection.execute(query).scalar_one_or_none()


def ingest_all(engine: Engine | None = None) -> dict[str, UUID]:
    """Load the three source files, one batch each."""
    data_dir = get_data_dir()
    return {name: ingest_file(data_dir / name, model, engine) for name, model in SOURCES.items()}


if __name__ == "__main__":
    for file_name, batch in ingest_all().items():
        print(f"{file_name:38s} batch {batch}")
