"""Guard of the illustrative cells: run against the stack, or show the saved snapshot (plans/005).

In ``stack`` mode the query runs, its table is saved in ``reports/snapshots/<name>.csv`` with its
provenance in ``<name>.json``, and the cell shows what it reads back from the file. In ``offline``
mode (the jury) the database is never called: the cell shows the same file. Both modes therefore
display exactly the same table. A missing snapshot offline is a delivery defect: it raises.
"""

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from sqlalchemy import Engine, text

from risque_fournisseur.config import find_project_root, get_settings

MARKER = (
    "# ILLUSTRATIVE — requires the stack (database, API or Grafana); "
    "offline shows the saved snapshot"
)


class SnapshotMissing(FileNotFoundError):
    """Offline, an illustrative cell found no snapshot to show."""


def get_snapshot_dir(start: Path | None = None) -> Path:
    return find_project_root(start) / get_settings().snapshot_dir_name


def requires_stack(
    name: str,
    query: Callable[[Engine], pd.DataFrame],
    *,
    mode: str | None = None,
    engine: Engine | None = None,
    snapshot_dir: Path | None = None,
) -> pd.DataFrame:
    """The table of an illustrative cell, live (``stack``) or from its snapshot (``offline``)."""
    mode = mode or get_settings().notebook_mode
    snapshot_dir = snapshot_dir or get_snapshot_dir()
    table_path, meta_path = snapshot_dir / f"{name}.csv", snapshot_dir / f"{name}.json"
    if mode == "stack":
        if engine is None:
            from risque_fournisseur.db import get_engine

            engine = get_engine()
        frame = query(engine)
        with engine.connect() as connection:
            revision = connection.execute(text("SELECT version_num FROM alembic_version")).scalar()
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        frame.to_csv(table_path, index=frame.index.name is not None)
        meta = {
            "name": name,
            "query": f"{query.__module__}.{query.__qualname__}",
            "produced_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "alembic_revision": revision,
            "rows": len(frame),
            "index": frame.index.name,
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        source = "live from the database, snapshot saved"
    elif not (table_path.is_file() and meta_path.is_file()):
        raise SnapshotMissing(
            f"no snapshot {table_path.name} in {snapshot_dir}: "
            "run the notebook once with RF_NOTEBOOK_MODE=stack and the stack up"
        )
    else:
        source = "offline, database not queried"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    print(
        f"[{source}] snapshot of {meta['produced_at'][:10]}, Alembic revision "
        f"{meta['alembic_revision']}, query {meta['query']}"
    )
    frame = pd.read_csv(table_path)
    return frame.set_index(meta["index"]) if meta["index"] else frame
