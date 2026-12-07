"""Hyperparameter search at an equal, declared budget (P4.09).

Four models are tuned on the stored folds of the training set, with the simplified preparation of
section 9.1 and the same measure (PR-AUC): the logistic regression by an exhaustive grid (one
continuous parameter and a penalty: a grid says exactly what was tried), the random forest and the
two boostings by a random search (several continuous parameters). Each model gets the same number of
candidates. Spaces search first what controls overfitting: depth, leaves, learning rate,
regularisation. The forest was added at the review (plans/032): compared by default in 8.7, it had
not been tuned.
"""

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from risque_fournisseur.config import get_settings
from risque_fournisseur.preparation import DROPPED_ENRICHMENT, build_preparation

BUDGET = 40  # candidates per family, decided before the search (P4.09)


def _pipeline(model, scale: bool) -> Pipeline:
    preparation = build_preparation(scale=scale, exclude=DROPPED_ENRICHMENT)
    return Pipeline([("prepare", preparation), ("model", model)])


def search_spaces(prevalence: float) -> dict:
    """(pipeline, space, method) for each tuned model, from the simplest to the most complex (the
    order the choice rule walks through); the space is written in full here."""
    seed = get_settings().random_seed
    return {
        "logistic_regression": (
            _pipeline(
                LogisticRegression(
                    class_weight="balanced", solver="liblinear", max_iter=5000, random_state=seed
                ),  # liblinear shuffles the rows: seeded, a replay gives the same numbers (A2)
                scale=True,
            ),
            # l1_ratio 0 = L2 penalty, 1 = L1 ("penalty" is deprecated since scikit-learn 1.8)
            {"model__C": np.logspace(-3, 2, BUDGET // 2).tolist(), "model__l1_ratio": [0.0, 1.0]},
            "grid",
        ),
        "random_forest": (
            _pipeline(
                RandomForestClassifier(
                    class_weight="balanced_subsample", random_state=seed, n_jobs=1
                ),  # as compared by default in 8.7; the search runs the candidates in parallel
                False,
            ),
            {
                "model__n_estimators": randint(100, 600),
                "model__max_depth": randint(3, 16),
                "model__min_samples_leaf": randint(5, 100),
                "model__max_features": uniform(0.1, 0.8),
                "model__max_samples": uniform(0.5, 0.5),
            },
            "random",
        ),
        "hist_gradient_boosting": (
            _pipeline(
                HistGradientBoostingClassifier(class_weight="balanced", random_state=seed), False
            ),
            {
                "model__learning_rate": loguniform(0.01, 0.3),
                "model__max_iter": randint(50, 500),
                "model__max_leaf_nodes": randint(4, 32),
                "model__min_samples_leaf": randint(20, 200),
                "model__l2_regularization": loguniform(1e-3, 10),
            },
            "random",
        ),
        "xgboost": (
            _pipeline(
                XGBClassifier(
                    scale_pos_weight=(1 - prevalence) / prevalence, random_state=seed, n_jobs=1
                ),
                False,
            ),
            {
                "model__learning_rate": loguniform(0.01, 0.3),
                "model__n_estimators": randint(50, 500),
                "model__max_depth": randint(2, 7),
                "model__min_child_weight": loguniform(1, 20),
                "model__subsample": uniform(0.6, 0.4),
                "model__colsample_bytree": uniform(0.5, 0.5),
                "model__reg_lambda": loguniform(0.1, 10),
            },
            "random",
        ),
    }


def run_search(pipeline, space, method: str, X, y, splits):
    """One search, on the stored folds, train scores kept to read overfitting."""
    common = {
        "cv": splits,
        "scoring": "average_precision",
        "return_train_score": True,
        "refit": False,  # the final model is refitted once, after the choice (P4.19)
        "n_jobs": -1,
    }
    if method == "grid":
        return GridSearchCV(pipeline, space, **common)
    seed = get_settings().random_seed
    return RandomizedSearchCV(pipeline, space, n_iter=BUDGET, random_state=seed, **common)


def _fold_columns(results) -> list[str]:
    return sorted(k for k in results if k.startswith("split") and k.endswith("_test_score"))


def ranking(search, top: int = 5) -> pd.DataFrame:
    """The candidates by CV score, with the spread between folds and the train / CV gap.

    The spread is recomputed with n - 1 (as ``pandas.std`` everywhere else in the notebook):
    scikit-learn's ``std_test_score`` divides by n and would give another number for the same folds.
    """
    results = pd.DataFrame(search.cv_results_)
    table = pd.DataFrame(
        {
            "PR-AUC (CV)": results["mean_test_score"],
            "écart type": results[_fold_columns(search.cv_results_)].std(axis=1, ddof=1),
            "PR-AUC (données vues)": results["mean_train_score"],
            "écart vues / CV": results["mean_train_score"] - results["mean_test_score"],
            "entraînement (s)": results["mean_fit_time"],
            "réglage": results["params"].map(
                lambda p: {k.removeprefix("model__"): v for k, v in p.items()}
            ),
        }
    )
    return table.sort_values("PR-AUC (CV)", ascending=False).head(top)


def best_fold_scores(search) -> pd.DataFrame:
    """The per-fold PR-AUC of the best candidate, in the shape of ``validation.cv_scores``."""
    results = search.cv_results_
    best = int(np.argmax(results["mean_test_score"]))
    folds = [results[f"split{i}_test_score"][best] for i in range(len(_fold_columns(results)))]
    return pd.DataFrame({"pr_auc": folds}, index=pd.RangeIndex(1, len(folds) + 1, name="fold"))
