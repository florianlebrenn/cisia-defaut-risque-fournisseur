"""What the model loses when a variable is shuffled, and what it gains from each decoy (plans/010).

Permutation importance is measured out of fold: in each stored fold, the model fitted on the other
folds scores the validation suppliers, then one variable of the gold is shuffled among them (all its
prepared columns at once, interaction included) and the drop in PR-AUC is kept. The test is never
read. The decoys are then judged by the rule of P4.08: refitted without the decoy, does the model
lose more than the spread of the paired differences?
"""

import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from risque_fournisseur.config import get_settings
from risque_fournisseur.validation import fitted_folds

N_REPEATS = 10  # shuffles per variable and per fold


def permutation_drops(
    pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, splits, variables
) -> pd.DataFrame:
    """Drop in PR-AUC when each variable is shuffled; one row per variable, one column per fold."""
    seed = get_settings().random_seed
    drops = {}
    for number, (fitted, (_, validation)) in enumerate(
        zip(fitted_folds(pipeline, X, y, splits), splits, strict=True), start=1
    ):
        result = permutation_importance(
            fitted,
            X.iloc[validation],
            y.iloc[validation],
            scoring="average_precision",
            n_repeats=N_REPEATS,
            random_state=seed,
        )
        drops[number] = pd.Series(result.importances_mean, index=X.columns)
    return pd.DataFrame(drops).loc[list(variables)].rename_axis(columns="fold")


def summarise_drops(drops: pd.DataFrame) -> pd.DataFrame:
    """Mean drop across folds and its spread, strongest first."""
    summary = pd.DataFrame({"drop": drops.mean(axis=1), "spread": drops.std(axis=1)})
    return summary.sort_values("drop", ascending=False)


def dropped_by_rule(gains: dict[str, dict]) -> tuple[str, ...]:
    """The variables whose paired gain does not beat its spread (rule of P4.08), in given order."""
    return tuple(name for name, gain in gains.items() if not gain["gain"] > gain["spread"])
