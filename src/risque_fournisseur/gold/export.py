"""Export the gold layer to Parquet with a manifest, and read it back (plans/004 § 6, plans/001).

The notebook never reads the database: it reads ``data/gold/<version>/``, two Parquet files (one per
gold table) and a ``manifest.json`` holding the SHA-256 of each file. ``load_gold`` checks every
hash and refuses a forbidden column among the features before returning anything. A published
version is immutable: exporting different content under the same version is refused, a new
version is required.
"""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pyarrow
from sqlalchemy import Engine, select, text

from risque_fournisseur.config import get_settings
from risque_fournisseur.db import get_engine
from risque_fournisseur.db.models import GoldSupplierFeatures, GoldSupplierOutcomes
from risque_fournisseur.features import FORBIDDEN_FEATURES
from risque_fournisseur.gold.build import AUDIT_COLUMNS
from risque_fournisseur.paths import get_gold_dir
from risque_fournisseur.silver.frame import as_analysis_types

TABLES = {
    "features": GoldSupplierFeatures.__table__,
    "outcomes": GoldSupplierOutcomes.__table__,
}
MANIFEST = "manifest.json"
KEY = "fournisseur_key"


class ExportError(RuntimeError):
    """The export or its manifest is inconsistent: nothing may be read or overwritten."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_gold(engine: Engine) -> tuple[dict[str, pd.DataFrame], dict]:
    """Both gold tables without the audit columns, and the facts of the build."""
    frames = {}
    with engine.connect() as connection:
        for name, table in TABLES.items():
            frames[name] = pd.read_sql(select(table), connection)
        revision = connection.execute(text("SELECT version_num FROM alembic_version")).scalar()
    versions = sorted(set(frames["features"]["feature_version"]))
    if len(versions) != 1:
        raise ExportError(f"the gold mixes several feature versions: {versions}")
    frames = {
        name: as_analysis_types(frame.drop(columns=list(AUDIT_COLUMNS)))
        for name, frame in frames.items()
    }
    facts = {"feature_version": versions[0], "alembic_revision": revision}
    return frames, facts


def write_export(frames: dict[str, pd.DataFrame], out_dir: Path, facts: dict) -> dict:
    """Write one Parquet file per table and the manifest; refuse to change a published version."""
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, frame in frames.items():
        path = out_dir / f"{name}.parquet"
        # Same rows in another order give another file: the order is fixed here, not by the base.
        new = frame.sort_values(KEY, ignore_index=True)
        if path.exists():
            if not pd.read_parquet(path).equals(new):
                raise ExportError(f"{out_dir.name} is published and differs: export a new version")
        else:
            new.to_parquet(path, engine="pyarrow", index=False)
        files[path.name] = {
            "sha256": sha256(path),
            "rows": len(new),
            "columns": {column: str(dtype) for column, dtype in new.dtypes.items()},
        }
    manifest_path = out_dir / MANIFEST
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["files"] != files:
            raise ExportError(f"{out_dir.name}: the manifest no longer matches its files")
        return manifest
    manifest = {
        "version": out_dir.name,
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "random_seed": get_settings().random_seed,
        # the bytes of a Parquet file depend on the writer version (measured: 25 and 26 differ)
        "writer": f"pyarrow {pyarrow.__version__}",
        **facts,
        "files": files,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def export_gold(version: str, engine: Engine | None = None) -> dict:
    """Database -> ``data/gold/<version>/``; needs the stack."""
    frames, facts = read_gold(engine or get_engine())
    return write_export(frames, get_gold_dir(version), facts)


def load_gold(version: str, gold_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(features, outcomes) indexed by supplier key, after checking the manifest; no database."""
    gold_dir = gold_dir or get_gold_dir(version)
    manifest_path = gold_dir / MANIFEST
    if not manifest_path.is_file():
        raise ExportError(f"no manifest in {gold_dir}: run `make gold-export` with the stack up")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frames = {}
    for name in TABLES:
        path = gold_dir / f"{name}.parquet"
        expected = manifest["files"][path.name]
        if sha256(path) != expected["sha256"]:
            raise ExportError(f"{path.name}: SHA-256 differs from the manifest")
        frame = pd.read_parquet(path)
        if list(frame.columns) != list(expected["columns"]) or len(frame) != expected["rows"]:
            raise ExportError(f"{path.name}: columns or rows differ from the manifest")
        frames[name] = frame.set_index(KEY)
    leaked = set(FORBIDDEN_FEATURES) & set(frames["features"].columns)
    if leaked:
        raise ExportError(f"forbidden columns among the features: {sorted(leaked)}")
    if not frames["features"].index.equals(frames["outcomes"].index):
        raise ExportError("features and outcomes do not hold the same suppliers in the same order")
    return frames["features"], frames["outcomes"]


if __name__ == "__main__":
    import sys

    exported = export_gold(sys.argv[1] if len(sys.argv) > 1 else "gold_v1")
    for file_name, entry in exported["files"].items():
        print(f"{file_name:18s} {entry['rows']} rows  sha256 {entry['sha256']}")
