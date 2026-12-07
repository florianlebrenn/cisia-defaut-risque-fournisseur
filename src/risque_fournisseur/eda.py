"""Exploration against the target (section 6): one variable at a time.

Measured on the full data, these figures are hypotheses (decision of 2026-10-26, option B), to be
confirmed on the training set. Every rate comes with its count and a 95 % interval, so that a gap
of two points between two categories of a few hundred suppliers is not read as a signal.
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

Z_95 = 1.96


def univariate_auc(frame: pd.DataFrame, target: pd.Series) -> pd.DataFrame:
    """ROC AUC of each numeric column used alone as a score, empty cells left out.

    0.5 is chance. Below 0.5 the variable separates too, in reverse (low values = risk): the
    ``separation`` column folds both directions onto 0.5-1 and ``sens`` keeps the direction.
    """
    rows = {}
    for column in frame.columns:
        filled = frame[column].notna()
        auc = roc_auc_score(target[filled], frame.loc[filled, column])
        rows[column] = {
            "ROC AUC": auc,
            "séparation": max(auc, 1 - auc),
            "sens": "plus élevé = plus de risque" if auc >= 0.5 else "plus bas = plus de risque",
            "médiane à risque": frame.loc[filled & target, column].median(),
            "médiane saine": frame.loc[filled & ~target, column].median(),
            "renseignés": int(filled.sum()),
        }
    result = pd.DataFrame(rows).T
    numbers = ["ROC AUC", "séparation", "médiane à risque", "médiane saine"]
    result[numbers] = result[numbers].astype(float)
    result["renseignés"] = result["renseignés"].astype(int)
    return result.sort_values("séparation", ascending=False)


def rate_by_category(values: pd.Series, target: pd.Series) -> pd.DataFrame:
    """Share of positives per category, with its count and a normal 95 % confidence interval."""
    table = target.groupby(values).agg(taux="mean", effectif="size")
    margin = Z_95 * np.sqrt(table["taux"] * (1 - table["taux"]) / table["effectif"])
    table["bas"] = (table["taux"] - margin).clip(lower=0)
    table["haut"] = (table["taux"] + margin).clip(upper=1)
    return table.sort_values("taux")


def rate_grid(rows: pd.Series, columns: pd.Series, target: pd.Series) -> pd.DataFrame:
    """Share of positives for each pair of categories, with the count of each cell."""
    grouped = target.groupby([rows, columns], observed=True).agg(taux="mean", effectif="size")
    return grouped.unstack()


def interaction_test(first: pd.Series, second: pd.Series, target: pd.Series) -> dict:
    """Likelihood-ratio test of a product term in a logistic model: does the effect of one variable
    depend on the level of the other? Rows with an empty cell are left out; both variables are
    standardised so that the product coefficient is readable.
    """
    filled = first.notna() & second.notna()
    a, b = (s[filled] for s in (first, second))
    a, b = (a - a.mean()) / a.std(), (b - b.mean()) / b.std()
    y = target[filled].astype(int)

    def log_likelihood(features: np.ndarray) -> tuple[float, LogisticRegression]:
        model = LogisticRegression(C=1e6, max_iter=1000).fit(features, y)
        probabilities = model.predict_proba(features)[:, 1]
        return -log_loss(y, probabilities, normalize=False), model

    without, _ = log_likelihood(np.c_[a, b])
    with_product, model = log_likelihood(np.c_[a, b, a * b])
    statistic = 2 * (with_product - without)
    return {
        "statistique": statistic,
        "p": float(stats.chi2.sf(statistic, df=1)),
        "coefficient du produit": float(model.coef_[0][2]),
        "renseignés": int(filled.sum()),
    }


def independence_test(values: pd.Series, target: pd.Series) -> dict:
    """Chi-square test of independence between a categorical variable and the target, with
    Cramér's V (0 = no link, 1 = the category gives the target). Not rejecting independence is
    not a proof of absence: it bounds the effect, it does not cancel it.
    """
    table = pd.crosstab(values, target)
    statistic, p_value, dof, _ = stats.chi2_contingency(table)
    cramers_v = np.sqrt(statistic / (table.to_numpy().sum() * (min(table.shape) - 1)))
    return {
        "khi-deux": float(statistic),
        "ddl": int(dof),
        "p": float(p_value),
        "V de Cramér": float(cramers_v),
        "effectif": int(table.to_numpy().sum()),
    }
