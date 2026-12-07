"""Silver-like frames rebuilt from the CSV files, for the notebook (no database, no secret).

The jury receives the notebook and the data, not the stack. The exploration therefore reads the raw
file through the very functions that build the silver (``build.transform_supplier``): same rules,
same values, checked against the database by ``tests/test_silver_frame.py``. Exact copies are
dropped as in silver (first occurrence kept); the index is the line number in the source file.
The supplier key is not computed: the exploration needs no identifier.
"""

import pandas as pd

from risque_fournisseur.dates import parse_date
from risque_fournisseur.derive import tenure_years
from risque_fournisseur.profiling import load_raw
from risque_fournisseur.silver.build import DomainViolations, transform_category, transform_supplier

SOURCE_FILE = "risque_fournisseur_complet.csv"
REFERENTIAL_FILE = "referentiel_categorie_achat.csv"
FIRST_DATA_LINE = 2  # line 1 holds the header, as in bronze.source_row_number


def supplier_frames(file_name: str = SOURCE_FILE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(known at the review, observed afterwards): two frames sharing one index."""
    raw = load_raw(file_name)
    raw.index = pd.RangeIndex(FIRST_DATA_LINE, FIRST_DATA_LINE + len(raw), name="source_row_number")
    raw = raw[~raw.duplicated(keep="first")]
    suppliers, outcomes, violations = {}, {}, []
    for line, row in raw.iterrows():
        values = row.to_dict()
        values["date_referencement_on"] = parse_date(values["date_referencement"])
        values["anciennete_calculee_ans"] = tenure_years(values["date_referencement"])
        supplier, outcome, problems = transform_supplier(values, secret=None)
        violations += [f"line {line}: {p}" for p in problems]
        suppliers[line], outcomes[line] = supplier, outcome
    if violations:
        raise DomainViolations(violations)
    known = pd.DataFrame.from_dict(suppliers, orient="index").drop(columns="fournisseur_key")
    after = pd.DataFrame.from_dict(outcomes, orient="index").drop(columns="fournisseur_key")
    for frame in (known, after):
        frame.index.name = "source_row_number"
    return as_analysis_types(known), as_analysis_types(after)


def as_analysis_types(frame: pd.DataFrame) -> pd.DataFrame:
    """Decimals become floats (NaN where absent); dates become datetime64."""
    out = frame.copy()
    for column in out.columns:
        sample = out[column].dropna()
        if sample.empty:
            continue
        first = sample.iloc[0]
        if type(first).__name__ == "Decimal":
            out[column] = pd.to_numeric(out[column].astype(object), errors="raise").astype(float)
        elif type(first).__name__ == "date":
            out[column] = pd.to_datetime(out[column])
    return out


def category_frame(file_name: str = REFERENTIAL_FILE) -> pd.DataFrame:
    """The purchase-category referential as in silver, indexed by category label."""
    rows, violations = [], []
    for line, row in enumerate(load_raw(file_name).to_dict("records"), start=FIRST_DATA_LINE):
        category, problems = transform_category(row)
        violations += [f"line {line}: {p}" for p in problems]
        rows.append(category)
    if violations:
        raise DomainViolations(violations)
    return as_analysis_types(pd.DataFrame(rows).set_index("categorie_achat"))
