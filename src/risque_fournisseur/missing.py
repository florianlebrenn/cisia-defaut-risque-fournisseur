"""Probes on missing values (P2.15): how many, and do they fall at random?

Three checks, each a hypothesis test, never a proof: the number of empty cells per row against what
independent columns would give, the link between an empty cell and a group (size, target), with a
Bonferroni threshold when several columns are tested at once. Any link with the target found on the
full data is a hypothesis to confirm on the training set (decision of 2026-10-26, option B).
"""

import numpy as np
import pandas as pd
from scipy import stats


def missing_mask(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """True where a raw cell is empty ('' in bronze, NULL in silver)."""
    return df[columns].eq("")


def missing_rates(mask: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"vides": mask.sum(), "taux": mask.mean()}).sort_values(
        "taux", ascending=False
    )


def empty_cells_per_row(mask: pd.DataFrame, top: int = 4) -> tuple[pd.DataFrame, float]:
    """Rows with 0, 1, ... empty cells, observed against independent columns; chi-square p-value.

    Under independence the count of empty cells in a row follows a Poisson-binomial law, built by
    convolving the per-column rates. Counts from ``top`` upwards are pooled so that every expected
    cell stays large enough for the chi-square test.
    """
    law = np.array([1.0])
    for rate in mask.mean():
        law = np.convolve(law, [1 - rate, rate])
    expected = law * len(mask)
    top = min(top, len(law) - 1)  # never more classes than columns + 1
    observed = np.bincount(mask.sum(axis=1), minlength=len(law)).astype(float)
    pooled_obs = np.append(observed[:top], observed[top:].sum())
    pooled_exp = np.append(expected[:top], expected[top:].sum())
    p_value = stats.chisquare(pooled_obs, f_exp=pooled_exp).pvalue
    labels = [str(k) for k in range(top)] + [f"{top} ou plus"]
    table = pd.DataFrame(
        {"observé": pooled_obs.astype(int), "attendu si indépendants": pooled_exp.round(1)},
        index=pd.Index(labels, name="cases vides par ligne"),
    )
    return table, float(p_value)


def missing_vs_group(mask: pd.DataFrame, group: pd.Series, alpha: float = 0.05) -> pd.DataFrame:
    """Chi-square of independence between 'empty' and a group, per column, Bonferroni-corrected."""
    threshold = alpha / mask.shape[1]
    rows = {}
    for column in mask.columns:
        table = pd.crosstab(mask[column], group)
        rows[column] = {"p": stats.chi2_contingency(table).pvalue}
    result = pd.DataFrame(rows).T
    result["significatif"] = result["p"] < threshold
    return result


def target_rate_if_missing(mask: pd.DataFrame, target: pd.Series, alpha: float = 0.05):
    """Share of positives when the cell is empty and when it is filled, with the corrected test."""
    rates = pd.DataFrame(
        {
            "à risque si vide": {c: target[mask[c]].mean() for c in mask.columns},
            "à risque si renseigné": {c: target[~mask[c]].mean() for c in mask.columns},
        }
    )
    return rates.join(missing_vs_group(mask, target, alpha))
