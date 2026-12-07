"""Prove a leak by a number (P3.03): does a column carry the answer?

Three measures, because one is not enough. A Pearson correlation underestimates a perfect leak whose
values vary (``mise_en_defaut_effective``: |r| = 0.89 while "> 0" reproduces the target 5 000 times
out of 5 000) and misses an exact implication (``incident_rupture_constate``: |r| = 0.75, yet every
rupture is a default). The ROC AUC sees the first; the **purity** sees the second: the largest share
of positives above any threshold, provided that the rule covers enough positives to be more than a
small accidental group. No honest predictor of a future event reaches a rule without exception.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

CONFIRMED_SEPARATION = 0.99
SUSPECT_SEPARATION = 0.90
SUSPECT_CORRELATION = 0.80
MIN_SUPPORT = 0.05  # share of all positives a pure rule must cover to count


def purity(values: pd.Series, target: pd.Series) -> tuple[float, float]:
    """Best share of positives among rows above (or below) a threshold, and the share of all
    positives that rule covers; rules covering less than ``MIN_SUPPORT`` are ignored."""
    filled = values.notna()
    v, y = values[filled].astype(float), target[filled].astype(int)
    positives = y.sum()
    best = (0.0, 0.0)
    for direction in (1, -1):
        counts = y.groupby(direction * v).agg(["sum", "size"]).sort_index(ascending=False)
        captured, rows = counts["sum"].cumsum(), counts["size"].cumsum()
        share = captured / rows
        support = captured / positives
        eligible = support >= MIN_SUPPORT
        if eligible.any():
            top = share[eligible].max()
            # among the thresholds reaching the best share, keep the one covering most positives
            covered = support[eligible & (share == top)].max()
            best = max(best, (float(top), float(covered)))
    return best


def leak_profile(frame: pd.DataFrame, target: pd.Series) -> pd.DataFrame:
    """One row per numeric or boolean column: the three measures and a verdict."""
    y = target.astype(int)
    rows = {}
    for column in frame.columns:
        values = frame[column].astype(float)
        filled = values.notna()
        auc = roc_auc_score(y[filled], values[filled])
        correlation = abs(np.corrcoef(values[filled], y[filled])[0, 1])
        share, support = purity(values, target)
        separation = max(auc, 1 - auc)
        if separation >= CONFIRMED_SEPARATION or share == 1.0:
            verdict = "fuite confirmée"
        elif separation >= SUSPECT_SEPARATION or correlation >= SUSPECT_CORRELATION:
            verdict = "à qualifier"
        else:
            verdict = "rien à signaler"
        rows[column] = {
            "|r| Pearson": correlation,
            "séparation (ROC AUC)": separation,
            "pureté maximale": share,
            "part des positifs couverts": support,
            "verdict": verdict,
        }
    result = pd.DataFrame(rows).T
    measures = [c for c in result.columns if c != "verdict"]
    result[measures] = result[measures].astype(float)
    return result.sort_values("séparation (ROC AUC)", ascending=False)
