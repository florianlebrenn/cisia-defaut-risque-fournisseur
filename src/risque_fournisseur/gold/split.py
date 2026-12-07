"""Set the train / test assignment and the cross-validation folds, once (plans/007).

The assignment depends only on the supplier keys, the target, the size and the seed: suppliers are
sorted by key before anything is drawn, so the order in which they are read changes nothing. It is
written in the base once; a second run with the same result writes nothing, a different result is
refused. One row per supplier is guaranteed by the silver (exact copies in quarantine): grouping the
folds by supplier would change nothing, so the folds are stratified, not grouped.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sqlalchemy import Engine, bindparam, select, update

from risque_fournisseur.config import get_settings
from risque_fournisseur.db import get_engine
from risque_fournisseur.db.models import GoldSupplierFeatures, GoldSupplierOutcomes
from risque_fournisseur.db.models.gold import CV_FOLDS

KEY = "fournisseur_key"
STRATA = ("risque_defaut", "taille_fournisseur")


class SplitError(RuntimeError):
    """The base already holds another assignment: the test set is never redrawn."""


def strata(frame: pd.DataFrame) -> pd.Series:
    return frame[STRATA[0]].astype(str) + " | " + frame[STRATA[1]].astype(str)


def assign(
    frame: pd.DataFrame, seed: int, test_size: float, n_folds: int = CV_FOLDS
) -> pd.DataFrame:
    """``split`` and ``cv_fold`` for a frame indexed by supplier key, holding the two strata."""
    frame = frame.sort_index()
    groups = strata(frame)
    train_keys, test_keys = train_test_split(
        frame.index.to_numpy(), test_size=test_size, stratify=groups, random_state=seed
    )
    out = pd.DataFrame({"split": "train", "cv_fold": pd.NA}, index=frame.index)
    out.loc[test_keys, "split"] = "test"
    train = np.sort(train_keys)
    folds = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for number, (_, held_out) in enumerate(folds.split(train, groups.loc[train]), start=1):
        out.loc[train[held_out], "cv_fold"] = number
    out["cv_fold"] = out["cv_fold"].astype("Int64")
    return out


def balance(features: pd.DataFrame, split: pd.Series) -> pd.DataFrame:
    """Train against test, variable by variable: standardised difference, modalities, empties."""
    train, test = features[split == "train"], features[split == "test"]
    rows = []
    for column in features.columns:
        row = {
            "variable": column,
            "empty_train_pct": round(100 * train[column].isna().mean(), 2),
            "empty_test_pct": round(100 * test[column].isna().mean(), 2),
        }
        if pd.api.types.is_numeric_dtype(features[column]) or features[column].dtype == bool:
            a, b = train[column].astype(float), test[column].astype(float)
            spread = np.sqrt((a.var() + b.var()) / 2)
            row["std_difference"] = round(abs(a.mean() - b.mean()) / spread, 4) if spread else 0.0
        else:
            one_side = set(train[column].dropna()) ^ set(test[column].dropna())
            row["modalities_on_one_side"] = len(one_side)
        rows.append(row)
    return pd.DataFrame(rows).set_index("variable")


def read_strata(engine: Engine) -> pd.DataFrame:
    features, outcomes = GoldSupplierFeatures.__table__, GoldSupplierOutcomes.__table__
    query = select(
        outcomes.c[KEY],
        outcomes.c.risque_defaut,
        features.c.taille_fournisseur,
        outcomes.c.split,
        outcomes.c.cv_fold,
    ).join(features, features.c[KEY] == outcomes.c[KEY])
    with engine.connect() as connection:
        frame = pd.read_sql(query, connection, index_col=KEY)
    frame["cv_fold"] = frame["cv_fold"].astype("Int64")
    return frame.sort_index()


def write_split(engine: Engine | None = None) -> dict:
    """Write the assignment once; refuse to replace a different one."""
    engine = engine or get_engine()
    settings = get_settings()
    current = read_strata(engine)
    drawn = assign(current, settings.random_seed, settings.test_size)
    if current["split"].notna().any():
        stored = current[["split", "cv_fold"]]
        if stored.equals(drawn[["split", "cv_fold"]]):
            return {"rows_written": 0}
        raise SplitError("the base holds another train / test assignment: it is never redrawn")
    outcomes = GoldSupplierOutcomes.__table__
    statement = (
        update(outcomes)
        .where(outcomes.c[KEY] == bindparam("b_key"), outcomes.c.split.is_(None))
        .values(split=bindparam("b_split"), cv_fold=bindparam("b_fold"))
    )
    rows = [
        {
            "b_key": key,
            "b_split": split,
            "b_fold": None if pd.isna(fold) else int(fold),
        }
        for key, split, fold in drawn[["split", "cv_fold"]].itertuples()
    ]
    with engine.begin() as connection:
        connection.execute(statement, rows)
    return {"rows_written": len(rows)}


if __name__ == "__main__":
    print(write_split())
    table = read_strata(get_engine())
    print(table.groupby(["split", "cv_fold"], dropna=False)["risque_defaut"].agg(["size", "mean"]))
