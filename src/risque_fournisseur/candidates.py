"""Model families compared in section 8.7 (P4.06), and the rule that picks one.

Each candidate is a ``Pipeline`` with the preparation of section 8.4: only the model changes.
Default settings, except the handling of the imbalance (24 % at risk), which each family expresses
its own way; tuning comes later, on the family retained (P4.09). The choice follows a rule written
before the results were seen: the simplest model whose PR-AUC is within one standard deviation of
the best.
"""

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from risque_fournisseur.baselines import logistic_baseline
from risque_fournisseur.config import get_settings
from risque_fournisseur.preparation import build_preparation

# from the simplest to the most complex: the order the choice rule walks through
COMPLEXITY_ORDER = ("logistic_regression", "random_forest", "hist_gradient_boosting", "xgboost")


def _tree_pipeline(model) -> Pipeline:
    return Pipeline([("prepare", build_preparation(scale=False)), ("model", model)])


def candidates(prevalence: float) -> dict[str, Pipeline]:
    """The four families; ``prevalence`` sets XGBoost's weight of the positive class."""
    seed = get_settings().random_seed
    return {
        "logistic_regression": logistic_baseline(),
        "random_forest": _tree_pipeline(
            RandomForestClassifier(class_weight="balanced_subsample", random_state=seed, n_jobs=-1)
        ),
        "hist_gradient_boosting": _tree_pipeline(
            HistGradientBoostingClassifier(class_weight="balanced", random_state=seed)
        ),
        "xgboost": _tree_pipeline(
            XGBClassifier(
                scale_pos_weight=(1 - prevalence) / prevalence, random_state=seed, n_jobs=-1
            )
        ),
    }


def simplest_within_one_std(results: dict[str, pd.DataFrame], measure: str = "pr_auc") -> str:
    """The simplest family whose mean is at least the best mean minus the best's spread."""
    means = {name: scores[measure].mean() for name, scores in results.items()}
    best = max(means, key=means.get)
    floor = means[best] - results[best][measure].std()
    return next(name for name in COMPLEXITY_ORDER if name in means and means[name] >= floor)
