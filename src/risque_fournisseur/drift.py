"""Drift of a panel against the training reference (docs/monitoring/drift_spec.md, P5.10).

PSI on 10 classes cut at the reference deciles (deduplicated: a variable with few values gets fewer
classes), plus one class for missing values; categorical variables use their modalities. Below 0.10
nothing to report, 0.10 to 0.25 to watch, from 0.25 strong drift. The KS test is informative
only, and only from 200 rows per sample. The alert fires when a monitored input or the score
reaches 0.25.
"""

from datetime import UTC, datetime

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

MONITORED = (
    "dependance_ca_pct",
    "sante_financiere_note",
    "retards_livraison_passes_pct",
    "capacite_production",
    "note_audit_fournisseur",
    "taux_defaut_qualite_pct",
    "nb_litiges_12m",
)
COMPOSITION = ("taille_fournisseur", "categorie_achat", "pays_siege")
SCORE = "probability"
PSI_WATCH, PSI_ALERT = 0.10, 0.25
MIN_ROWS = 200
EPSILON = 1e-4


def _psi(reference_shares: np.ndarray, current_shares: np.ndarray) -> float:
    r = np.clip(reference_shares, EPSILON, None)
    c = np.clip(current_shares, EPSILON, None)
    return float(np.sum((c - r) * np.log(c / r)))


def _numeric_shares(values: pd.Series, edges: np.ndarray) -> np.ndarray:
    present = values.dropna().to_numpy(dtype=float)
    counts = np.bincount(np.searchsorted(edges, present, side="right"), minlength=len(edges) + 1)
    return np.append(counts, values.isna().sum()) / len(values)  # last class: missing values


def psi_numeric(reference: pd.Series, current: pd.Series) -> float:
    edges = np.unique(np.nanquantile(reference.to_numpy(dtype=float), np.linspace(0.1, 0.9, 9)))
    return _psi(_numeric_shares(reference, edges), _numeric_shares(current, edges))


def psi_categorical(reference: pd.Series, current: pd.Series) -> float:
    levels = sorted(set(reference.dropna()) | set(current.dropna()))

    def shares(values):
        counts = values.value_counts().reindex(levels, fill_value=0).to_numpy()
        return np.append(counts, values.isna().sum()) / len(values)

    return _psi(shares(reference), shares(current))


def status(psi: float) -> str:
    if psi >= PSI_ALERT:
        return "dérive forte"
    if psi >= PSI_WATCH:
        return "à surveiller"
    return "RAS"


def drift_table(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    """One row per monitored variable: PSI, status, missing shares, KS p-value (informative)."""
    rows = {}
    numeric = [*MONITORED, *([SCORE] if SCORE in reference and SCORE in current else [])]
    for column in numeric:
        ks = None
        if min(reference[column].notna().sum(), current[column].notna().sum()) >= MIN_ROWS:
            ks = float(ks_2samp(reference[column].dropna(), current[column].dropna()).pvalue)
        psi = psi_numeric(reference[column], current[column])
        rows[column] = {
            "kind": "score" if column == SCORE else "input",
            "psi": psi,
            "ks_pvalue": ks,
        }
    for column in COMPOSITION:
        psi = psi_categorical(reference[column], current[column])
        rows[column] = {"kind": "composition", "psi": psi, "ks_pvalue": None}
    table = pd.DataFrame(rows).T
    table["psi"] = table["psi"].astype(float)
    table["status"] = table["psi"].map(status)
    table["missing_reference"] = [reference[c].isna().mean() for c in table.index]
    table["missing_window"] = [current[c].isna().mean() for c in table.index]
    return table


def alert(table: pd.DataFrame) -> int:
    """1 when a monitored input or the score reaches the strong-drift threshold."""
    watched = table[table["kind"].isin(["input", "score"])]
    return int((watched["psi"] >= PSI_ALERT).any())


def summary(table: pd.DataFrame, window: str, rows_reference: int, rows_window: int) -> dict:
    """What the exporter publishes: aggregates only, no supplier."""
    return {
        "window": window,
        "computed_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "rows_reference": rows_reference,
        "rows_window": rows_window,
        "psi": {feature: round(float(v), 4) for feature, v in table["psi"].items()},
        "alert": alert(table),
        "enough_rows": rows_window >= MIN_ROWS,
    }


def crisis(features: pd.DataFrame) -> pd.DataFrame:
    """A simulated downturn (spec, section 6): weaker finances, more delays, more disputes."""
    hit = features.copy()
    hit["sante_financiere_note"] = (hit["sante_financiere_note"] - 15).clip(0, 100)
    hit["retards_livraison_passes_pct"] = (hit["retards_livraison_passes_pct"] + 10).clip(0, 100)
    hit["nb_litiges_12m"] = hit["nb_litiges_12m"] + 1
    return hit
