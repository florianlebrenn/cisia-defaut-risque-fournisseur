"""Profile the raw files as text: count defects before correcting them.

Nothing here modifies the data. Numeric parsing is a probe that measures how many values could be
converted; outliers are flagged, never removed.
"""

import re

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from risque_fournisseur.config import get_settings
from risque_fournisseur.paths import get_data_dir

# Tokens that look filled but mean "missing" once stripped and lower-cased.
FAKE_EMPTY_TOKENS = frozenset({"na", "n/a", "nan", "null", "none", "-", "?", "nc"})
_UNIT_SUFFIX = re.compile(r"\s*(k€|€|%|j|jours?)\s*$", re.IGNORECASE)


def load_raw(file_name: str) -> pd.DataFrame:
    """Read a source CSV as text only: no type inference, no NA conversion, BOM removed."""
    path = get_data_dir() / file_name
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def shape_signature(value: str) -> str:
    """Abstract a value into its format: uppercase -> A, lowercase -> a, digit -> 9, runs collapsed.

    Examples: "FOU-001971" -> "A-9", "08 Aug 2021" -> "9 Aa 9", "3,2" -> "9,9".
    """
    if value == "":
        return "<empty>"
    mapped = re.sub(r"[A-ZÀ-Ý]", "A", value)
    mapped = re.sub(r"[a-zß-ÿ]", "a", mapped)
    mapped = re.sub(r"[0-9]", "9", mapped)
    return re.sub(r"(.)\1+", r"\1", mapped)


def is_fake_empty(value: str) -> bool:
    """True for whitespace-only values and placeholder tokens such as 'NA' or '-'."""
    stripped = value.strip()
    whitespace_only = stripped == "" and value != ""
    return whitespace_only or stripped.lower() in FAKE_EMPTY_TOKENS


def parse_number(value: str) -> float:
    """Probe: parse a number with spaces, units (%, k€, €) or a decimal comma; NaN if not."""
    cleaned = _UNIT_SUFFIX.sub("", value.strip()).replace(" ", "").replace(" ", "")
    cleaned = cleaned.replace(",", ".")
    try:
        return float(cleaned)
    except ValueError:
        return float("nan")


def empty_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Per column: strict empties (''), fake empties, and their share of rows."""
    strict = (df == "").sum()
    fake = df.apply(lambda col: col.map(is_fake_empty).sum())
    table = pd.DataFrame({"empty": strict, "fake_empty": fake})
    table["missing_pct"] = 100 * (table["empty"] + table["fake_empty"]) / len(df)
    return table.sort_values("missing_pct", ascending=False)


def duplicate_profile(df: pd.DataFrame, id_col: str) -> dict[str, int]:
    """Exact duplicate rows, and identifiers present more than once."""
    id_counts = df[id_col].value_counts()
    return {
        "rows": len(df),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "distinct_ids": int(df[id_col].nunique()),
        "ids_seen_more_than_once": int((id_counts > 1).sum()),
    }


def format_profile(df: pd.DataFrame, top: int = 3) -> pd.DataFrame:
    """Per column: raw and normalised cardinality, number of formats, most frequent formats."""
    rows = []
    for col in df.columns:
        values = df[col]
        shapes = values.map(shape_signature).value_counts()
        numeric = values[values.str.strip() != ""].map(parse_number)
        rows.append(
            {
                "column": col,
                "distinct_raw": values.nunique(),
                "distinct_normalised": values.str.strip().str.lower().nunique(),
                "formats": len(shapes),
                "top_formats": ", ".join(f"{s} ({n})" for s, n in shapes.head(top).items()),
                "numeric_parse_pct": 100 * numeric.notna().mean() if len(numeric) else 0.0,
            }
        )
    return pd.DataFrame(rows).set_index("column")


def numeric_frame(df: pd.DataFrame, min_parse_pct: float = 95.0) -> pd.DataFrame:
    """Probe the columns that are numbers stored as text and return them parsed (NaN if empty)."""
    parsed = {}
    for col in df.columns:
        filled = df[col][df[col].str.strip() != ""]
        if filled.empty:
            continue
        values = filled.map(parse_number)
        if 100 * values.notna().mean() >= min_parse_pct:
            parsed[col] = df[col].map(parse_number)
    return pd.DataFrame(parsed)


def iqr_outliers(numbers: pd.DataFrame, k: float = 1.5) -> pd.Series:
    """Count, per column, values outside [Q1 - k*IQR, Q3 + k*IQR]. Flags only."""
    q1, q3 = numbers.quantile(0.25), numbers.quantile(0.75)
    iqr = q3 - q1
    outside = (numbers < q1 - k * iqr) | (numbers > q3 + k * iqr)
    return outside.sum().sort_values(ascending=False)


def isolation_forest_flags(numbers: pd.DataFrame, seed: int | None = None) -> pd.Series:
    """Flag multivariate outliers with an Isolation Forest (median-imputed, fixed seed)."""
    seed = get_settings().random_seed if seed is None else seed
    filled = numbers.fillna(numbers.median())
    forest = IsolationForest(random_state=seed, contamination="auto")
    return pd.Series(forest.fit_predict(filled) == -1, index=numbers.index, name="if_outlier")


def correlations(numbers: pd.DataFrame, min_abs: float = 0.3) -> pd.DataFrame:
    """Pairs whose Pearson or Spearman correlation reaches ``min_abs`` in absolute value."""
    pearson, spearman = numbers.corr("pearson"), numbers.corr("spearman")
    cols = list(numbers.columns)
    pairs = [
        {"a": a, "b": b, "pearson": pearson.loc[a, b], "spearman": spearman.loc[a, b]}
        for i, a in enumerate(cols)
        for b in cols[i + 1 :]
    ]
    table = pd.DataFrame(pairs)
    strong = table[(table["pearson"].abs() >= min_abs) | (table["spearman"].abs() >= min_abs)]
    return strong.sort_values("spearman", key=np.abs, ascending=False).reset_index(drop=True)
