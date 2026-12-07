"""Errors of the audit list by group of suppliers: the fairness criterion R5 (plans/012).

R5 compares the **errors** across sizes, not the alert rates: sizes with more suppliers at risk
are expected to be flagged more often. Precision (at risk among the audited) and false alert rate
(healthy suppliers flagged) come with a Wilson interval. A ratio of false alert rates resting on
fewer than five expected false alerts in a group is declared inconclusive. Small groups also make
gaps by chance: a simulation with the same group sizes and one common rate says how often chance
alone does as badly.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm

from risque_fournisseur.config import get_settings

MAX_PRECISION_GAP = 0.10  # R5
MAX_FALSE_ALERT_RATIO = 2.0  # R5
MIN_EXPECTED_FALSE_ALERTS = 5  # below, the ratio is inconclusive (plans/012, D2)
N_DRAWS = 20_000


def wilson(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval of a proportion; (nan, nan) when there is no trial."""
    if trials == 0:
        return (np.nan, np.nan)
    z = norm.ppf(0.5 + confidence / 2)
    share = successes / trials
    centre = (share + z**2 / (2 * trials)) / (1 + z**2 / trials)
    half = z * np.sqrt(share * (1 - share) / trials + z**2 / (4 * trials**2)) / (1 + z**2 / trials)
    return (max(0.0, centre - half), min(1.0, centre + half))


def group_rates(y, flagged, groups, order=None) -> pd.DataFrame:
    """One row per group: sizes, prevalence, alert rate, precision, recall, false alert rate."""
    y, flagged = np.asarray(y, dtype=bool), np.asarray(flagged, dtype=bool)
    groups = np.asarray(groups)
    overall_false_alerts = (flagged & ~y).sum() / (~y).sum()
    rows = {}
    for group in order if order is not None else pd.unique(groups):
        rows_of = groups == group
        alerted, healthy = int((flagged & rows_of).sum()), int((~y & rows_of).sum())
        at_risk = int((y & rows_of).sum())
        tp, fp = int((flagged & y & rows_of).sum()), int((flagged & ~y & rows_of).sum())
        rows[group] = {
            "suppliers": int(rows_of.sum()),
            "prevalence": y[rows_of].mean(),
            "alerted": alerted,
            "alert_rate": alerted / rows_of.sum(),
            "tp": tp,
            "fp": fp,
            "precision": tp / alerted if alerted else np.nan,
            "precision_ci": wilson(tp, alerted),
            "recall": tp / at_risk if at_risk else np.nan,
            "false_alert_rate": fp / healthy,
            "false_alert_ci": wilson(fp, healthy),
            "expected_fp": overall_false_alerts * healthy,
        }
    return pd.DataFrame(rows).T


def r5_verdict(rates: pd.DataFrame) -> dict:
    """Precision gap and false alert ratio across groups, each held, broken or inconclusive."""
    precision = rates["precision"].astype(float).dropna()
    gap = float(precision.max() - precision.min())
    false_alerts = rates["false_alert_rate"].astype(float)
    ratio = float(false_alerts.max() / false_alerts.min()) if false_alerts.min() > 0 else np.inf
    if (rates["expected_fp"].astype(float) < MIN_EXPECTED_FALSE_ALERTS).any():
        ratio_status = "non concluant"
    else:
        ratio_status = "tenu" if ratio <= MAX_FALSE_ALERT_RATIO else "violé"
    return {
        "precision_gap": gap,
        "gap_status": "tenu" if gap <= MAX_PRECISION_GAP else "violé",
        "false_alert_ratio": ratio,
        "ratio_status": ratio_status,
    }


def chance_of_gaps(rates: pd.DataFrame, n: int = N_DRAWS) -> dict:
    """How often same-size groups sharing one rate show a gap or a ratio at least as large."""
    rng = np.random.default_rng(get_settings().random_seed)
    observed = r5_verdict(rates)
    alerted = rates["alerted"].astype(int).to_numpy()
    common = rates["tp"].sum() / alerted.sum()
    shares = rng.binomial(alerted, common, size=(n, len(alerted))) / alerted
    gaps = shares.max(axis=1) - shares.min(axis=1)
    healthy = (rates["suppliers"] * (1 - rates["prevalence"].astype(float))).round().astype(int)
    common_fa = rates["fp"].sum() / healthy.sum()
    fa = rng.binomial(healthy.to_numpy(), common_fa, size=(n, len(healthy))) / healthy.to_numpy()
    with np.errstate(divide="ignore"):
        ratios = fa.max(axis=1) / fa.min(axis=1)
    return {
        "p_gap": float((gaps >= observed["precision_gap"] - 1e-12).mean()),
        "p_ratio": float((ratios >= observed["false_alert_ratio"] - 1e-12).mean()),
        "chance_gap_median": float(np.median(gaps)),
        "chance_gap_above_threshold": float((gaps > MAX_PRECISION_GAP).mean()),
    }
