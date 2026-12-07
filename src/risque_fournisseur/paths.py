"""Path helpers: locate data from the project root, whatever the launch directory."""

from pathlib import Path

from risque_fournisseur.config import find_project_root, get_settings


def get_data_dir(start: Path | None = None) -> Path:
    """Return the raw data folder (``dataset/`` by default), failing loudly if it is missing."""
    data_dir = find_project_root(start) / get_settings().data_dir_name
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    return data_dir


def get_gold_dir(version: str, start: Path | None = None) -> Path:
    """Return the folder of one gold export (``data/gold/<version>/``); it may not exist yet."""
    return find_project_root(start) / get_settings().gold_dir_name / version
