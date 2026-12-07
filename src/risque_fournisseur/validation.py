"""Cross-validation on the stored folds (plans/007, 008).

The folds are read from ``gold_v2`` (column ``cv_fold``), never redrawn: every model is compared
on the same ones. The whole pipeline (preparation + model) is refitted in each fold, so that every
value learned by the preparation comes from the training part of the fold only.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import make_scorer
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline


def cv_splits(cv_fold: pd.Series) -> list[tuple[np.ndarray, np.ndarray]]:
    """(training positions, validation positions) for each stored fold, in fold order."""
    folds = cv_fold.astype("Int64").to_numpy()
    if pd.isna(folds).any():
        raise ValueError("cv_splits takes the training set only: a row has no fold")
    return [
        (np.flatnonzero(folds != number), np.flatnonzero(folds == number))
        for number in sorted(set(folds.tolist()))
    ]


def fitted_folds(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, splits) -> list[Pipeline]:
    """The pipeline refitted on the training part of each fold (preparation included)."""
    result = cross_validate(pipeline, X, y, cv=splits, return_estimator=True)
    return list(result["estimator"])


def precision_at_share(y_true, y_score, share: float) -> float:
    """Share of suppliers really at risk among the top ``share`` of the ranking (R1: the audits)."""
    k = max(1, round(share * len(y_score)))
    top = np.argsort(-np.asarray(y_score), kind="stable")[:k]
    return float(np.asarray(y_true)[top].mean())


def scorers(audit_share: float) -> dict:
    """The three measures of section 8.1, computed on the predicted probability of risk."""
    return {
        "pr_auc": "average_precision",
        "roc_auc": "roc_auc",
        "precision_at_k": make_scorer(
            precision_at_share, response_method="predict_proba", share=audit_share
        ),
    }


def cv_scores(pipeline: Pipeline, X, y, splits, audit_share: float) -> pd.DataFrame:
    """One row per fold: PR-AUC, ROC AUC and precision on the top ``audit_share``."""
    result = cross_validate(pipeline, X, y, cv=splits, scoring=scorers(audit_share))
    scores = pd.DataFrame(
        {name: result[f"test_{name}"] for name in scorers(audit_share)},
        index=pd.RangeIndex(1, len(splits) + 1, name="fold"),
    )
    # training time per fold, kept apart from the scores: it changes at every run
    scores.attrs["fit_seconds"] = result["fit_time"].tolist()
    return scores


def summarise(scores: pd.DataFrame) -> pd.Series:
    """'mean ± std' of each measure across folds."""
    return pd.Series(
        {name: f"{scores[name].mean():.3f} ± {scores[name].std():.3f}" for name in scores.columns}
    )


def paired_gain(reference: pd.DataFrame, other: pd.DataFrame, measure: str = "pr_auc") -> dict:
    """What ``reference`` gains over ``other``, fold by fold (same folds: a paired comparison).

    The noise to beat is the spread of the per-fold differences, not the spread of the scores:
    both models are scored on the same suppliers in each fold.
    """
    difference = reference[measure] - other[measure]
    return {"gain": float(difference.mean()), "spread": float(difference.std())}
