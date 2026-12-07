"""Why the retained model ranks a supplier where it does: SHAP values, out of fold (plans/009).

For a linear model, the SHAP value of a prepared input is its coefficient times its gap to the mean
of the background: ``beta * (x - mean)``, in log-odds. ``LinearExplainer`` computes it exactly,
provided the background is the whole training part of the fold: given raw data, the library keeps a
random sample of 100 rows only (``maskers.Independent``, ``max_samples=100``), and its mean is then
not the training mean. Each supplier is explained by the model fitted without it (the stored folds);
the test is never read. Contributions are then summed back to the variables of the gold, which keeps
the sum equal to the log-odds.
"""

import re
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.text import Text
from sklearn.pipeline import Pipeline

# LABELS stays importable from here: the notebook reads it from this module
from risque_fournisseur.factors import LABELS, source_variable  # noqa: F401
from risque_fournisseur.preparation import NOMINAL, ORDINAL
from risque_fournisseur.validation import fitted_folds

with warnings.catch_warnings():
    # shap imports tqdm.auto, which warns in a notebook without ipywidgets
    warnings.simplefilter("ignore")
    import shap

DECOYS = ("couleur_logo", "jour_referencement", "region_siege")


@dataclass(frozen=True)
class Explanations:
    """One row per explained supplier, in the order of ``X``; everything in log-odds."""

    contributions: pd.DataFrame  # one column per prepared input
    base: pd.Series  # log-odds of the background mean (one value per fold)
    log_odds: pd.Series  # what the model outputs, before the sigmoid
    fold: pd.Series
    coefficients: pd.DataFrame  # one row per fold, one column per prepared input


def out_of_fold(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, splits) -> Explanations:
    """SHAP values of every training supplier, by the model fitted on the other folds."""
    parts, coefficients = [], {}
    for number, (fitted, (fit_rows, explain_rows)) in enumerate(
        zip(fitted_folds(pipeline, X, y, splits), splits, strict=True), start=1
    ):
        prepare, model = fitted[:-1], fitted[-1]
        background = prepare.transform(X.iloc[fit_rows])
        explained = prepare.transform(X.iloc[explain_rows])
        masker = shap.maskers.Independent(background, max_samples=len(background))
        values = shap.LinearExplainer(model, masker)(explained)
        log_odds = model.decision_function(explained)
        assert np.allclose(values.values.sum(axis=1) + values.base_values, log_odds, atol=1e-6)
        parts.append(
            pd.DataFrame(values.values, index=explained.index, columns=explained.columns).assign(
                _base=values.base_values, _log_odds=log_odds, _fold=number
            )
        )
        coefficients[number] = pd.Series(model.coef_[0], index=explained.columns)
    frame = pd.concat(parts).loc[X.index]
    return Explanations(
        contributions=frame.drop(columns=["_base", "_log_odds", "_fold"]),
        base=frame["_base"],
        log_odds=frame["_log_odds"],
        fold=frame["_fold"],
        coefficients=pd.DataFrame(coefficients).T.rename_axis("fold"),
    )


def by_variable(contributions: pd.DataFrame) -> pd.DataFrame:
    """Contributions summed by variable of the gold: the sum per supplier is unchanged."""
    return contributions.T.groupby(source_variable, sort=False).sum().T


def impact_shares(grouped: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute contribution of each variable, its share of the total, and running total."""
    impact = grouped.abs().mean().sort_values(ascending=False)
    share = impact / impact.sum()
    return pd.DataFrame({"impact": impact, "share": share, "cumulative": share.cumsum()})


def variables_for(shares: pd.DataFrame, cover: float = 0.80) -> int:
    """How many variables, from the strongest, carry ``cover`` of the total impact."""
    return int((shares["cumulative"] < cover).sum()) + 1


def active_folds(coefficients: pd.DataFrame) -> pd.Series:
    """In how many folds the L1 penalty kept at least one coefficient of each variable."""
    return (coefficients != 0).T.groupby(source_variable, sort=False).any().T.sum()


def top_factors(grouped_row: pd.Series, n: int = 3) -> list[str]:
    """The ``n`` variables that push this supplier's risk up the most (R6), strongest first."""
    pushing = grouped_row[grouped_row > 0].sort_values(ascending=False)
    return list(pushing.index[:n])


def display_values(X: pd.DataFrame, variables) -> pd.DataFrame:
    """The value of each variable as a number, for the colour of a beeswarm (nominal: empty)."""
    shown = {}
    for variable in variables:
        if variable in NOMINAL:
            shown[variable] = np.full(len(X), np.nan)
        elif variable in ORDINAL:
            order = {value: code for code, value in enumerate(ORDINAL[variable])}
            shown[variable] = X[variable].map(order).astype(float)
        elif variable == "sante_x_dependance":
            shown[variable] = X["sante_financiere_note"] * X["dependance_ca_pct"]
        else:
            shown[variable] = X[variable].astype(float)
    return pd.DataFrame(shown, index=X.index)


def as_shap(grouped: pd.DataFrame, base: pd.Series, data: pd.DataFrame) -> shap.Explanation:
    """A shap ``Explanation`` by variable of the gold, with French labels, for the shap plots."""
    return shap.Explanation(
        values=grouped.to_numpy(),
        base_values=base.to_numpy(),
        data=data[grouped.columns].to_numpy(),
        feature_names=[LABELS[variable] for variable in grouped.columns],
    )


SHAP_TEXTS = (
    (r"^Sum of (\d+) other features$", r"somme des \1 autres variables"),
    (r"^(\d+) other features$", r"\1 autres variables"),
    (r"^High$", "haute"),
    (r"^Low$", "basse"),
)


def _french(text: str) -> str:
    for pattern, french in SHAP_TEXTS:
        text = re.sub(pattern, french, text)
    return text


def in_french(figure: Figure) -> Figure:
    """Translate the English texts the shap plots write themselves (figures for the business).

    Tick labels are rebuilt at drawing time: they are replaced through ``set_ticks``, not edited.
    """
    for ax in figure.axes:
        for axis in (ax.xaxis, ax.yaxis):
            labels = [label.get_text() for label in axis.get_ticklabels()]
            if any(_french(label) != label for label in labels):
                axis.set_ticks(axis.get_ticklocs(), [_french(label) for label in labels])
    for text in figure.findobj(Text):
        text.set_text(_french(text.get_text()))
    return figure
