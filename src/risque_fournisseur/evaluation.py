"""The single reading of the test set: measures at the audit capacity, with intervals (plans/011).

The test is read once, by one notebook cell, with the final model fitted on the whole training set.
Uncertainty comes from a bootstrap of the test suppliers: the same resampled suppliers score every
model, so a difference between two models is measured pair by pair.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from risque_fournisseur.config import get_settings

N_BOOTSTRAP = 2000


def at_k(y_true, y_score, k: int, beta: float = 1.0) -> dict:
    """Confusion counts, precision, recall and F-beta when the first ``k`` suppliers are flagged."""
    y_true = np.asarray(y_true, dtype=int)
    flagged = np.zeros(len(y_true), dtype=bool)
    flagged[np.argsort(-np.asarray(y_score), kind="stable")[:k]] = True
    tp = int((flagged & (y_true == 1)).sum())
    fp, fn = int(flagged.sum()) - tp, int(y_true.sum()) - tp
    precision, recall = tp / k, tp / (tp + fn)
    fbeta = (1 + beta**2) * precision * recall / (beta**2 * precision + recall) if tp else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": len(y_true) - tp - fp - fn,
        "precision": precision,
        "recall": recall,
        "fbeta": fbeta,
    }


def bootstrap(
    y_true,
    scores: dict[str, np.ndarray],
    measures: dict[str, Callable],
    differences: tuple[tuple[str, str], ...] = (),
    n: int = N_BOOTSTRAP,
) -> pd.DataFrame:
    """Value and 95 % percentile interval of each measure and of each paired difference a − b."""
    rng = np.random.default_rng(get_settings().random_seed)
    y_true = np.asarray(y_true, dtype=int)
    draws = {
        (m, s): [] for m in measures for s in [*scores, *(f"{a} − {b}" for a, b in differences)]
    }
    for _ in range(n):
        rows = rng.integers(0, len(y_true), len(y_true))  # the same suppliers for every score
        values = {
            (m, s): fn(y_true[rows], score[rows])
            for m, fn in measures.items()
            for s, score in scores.items()
        }
        for (m, s), value in values.items():
            draws[(m, s)].append(value)
        for m in measures:
            for a, b in differences:
                draws[(m, f"{a} − {b}")].append(values[(m, a)] - values[(m, b)])
    point = {(m, s): fn(y_true, score) for m, fn in measures.items() for s, score in scores.items()}
    for m in measures:
        for a, b in differences:
            point[(m, f"{a} − {b}")] = point[(m, a)] - point[(m, b)]
    return pd.DataFrame(
        {
            "value": pd.Series(point),
            "low": pd.Series({key: np.percentile(v, 2.5) for key, v in draws.items()}),
            "high": pd.Series({key: np.percentile(v, 97.5) for key, v in draws.items()}),
        }
    ).rename_axis(["measure", "score"])
