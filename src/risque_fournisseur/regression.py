"""Secondary target: the expected delivery time of a supplier, in days (plans/013).

A model of its own, with its own weights: same suppliers, same stored folds, same lock on the inputs
(``make_inputs`` refuses both targets and the leaks), but its own target and its own measures. The
error is measured in days (MAE, lower is better), with RMSE and R². Variables are judged by the rule
of P4.08, read on the MAE: a variable stays only if removing it costs more than the spread of the
paired differences. The choice of family follows the rule of P4.06: the simplest family whose MAE is
within one standard deviation of the best.
"""

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_validate
from sklearn.pipeline import Pipeline

from risque_fournisseur.config import get_settings
from risque_fournisseur.preparation import build_preparation

TARGET = "delai_livraison_moyen_jours"
BUDGET = 20  # candidates per family, declared before the search
COMPLEXITY_ORDER = ("ridge", "hist_gradient_boosting")  # from the simplest
SCORING = {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"}
PAST_DELAYS = "retards_livraison_passes_pct"
DELAY_BOUNDS = (1, 120)  # range of the delay in the brief, in days


class BoundedRegressor(RegressorMixin, BaseEstimator):
    """A regressor whose predictions are kept within ``bounds``: a line knows no floor.

    The ridge predicted less than one day for 34 training suppliers (down to −4.6 days); 9 % of the
    observed delays sit exactly on the floor of one day (plans/013, decision of the learner).
    """

    def __init__(self, regressor, bounds=DELAY_BOUNDS):
        self.regressor = regressor
        self.bounds = bounds

    def fit(self, X, y):
        self.regressor_ = clone(self.regressor).fit(X, y)
        return self

    def predict(self, X):
        return np.clip(self.regressor_.predict(X), *self.bounds)


def regression_scores(pipeline: Pipeline, X, y, splits) -> pd.DataFrame:
    """One row per fold: MAE and RMSE in days (positive), R²."""
    result = cross_validate(pipeline, X, y, cv=splits, scoring=SCORING)
    return pd.DataFrame(
        {
            "mae": -result["test_mae"],
            "rmse": -result["test_rmse"],
            "r2": result["test_r2"],
        },
        index=pd.RangeIndex(1, len(splits) + 1, name="fold"),
    )


def baselines() -> dict[str, Pipeline]:
    """The median for everyone, and the past delays alone in a straight line."""
    one_column = ColumnTransformer([("past", SimpleImputer(strategy="median"), [PAST_DELAYS])])
    return {
        "median": Pipeline(
            [("prepare", build_preparation()), ("model", DummyRegressor(strategy="median"))]
        ),
        "past_delays": Pipeline([("prepare", one_column), ("model", LinearRegression())]),
    }


def families(exclude: tuple[str, ...] = ()) -> dict[str, Pipeline]:
    """Ridge (linear, scaled inputs) and gradient boosting on trees, default settings."""
    seed = get_settings().random_seed
    return {
        "ridge": Pipeline(
            [("prepare", build_preparation(scale=True, exclude=exclude)), ("model", Ridge())]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                ("prepare", build_preparation(exclude=exclude)),
                ("model", HistGradientBoostingRegressor(random_state=seed)),
            ]
        ),
    }


def search_spaces(exclude: tuple[str, ...] = ()) -> dict:
    """(pipeline, space, method) for each family, at the same declared budget."""
    pipelines = families(exclude)
    return {
        "ridge": (
            pipelines["ridge"],
            {"model__alpha": np.logspace(-3, 3, BUDGET).tolist()},
            "grid",
        ),
        "hist_gradient_boosting": (
            pipelines["hist_gradient_boosting"],
            {
                "model__learning_rate": loguniform(0.01, 0.3),
                "model__max_iter": randint(50, 400),
                "model__max_depth": randint(2, 7),
                "model__min_samples_leaf": randint(10, 100),
                "model__l2_regularization": loguniform(1e-3, 10),
            },
            "random",
        ),
    }


def run_search(pipeline, space, method: str, X, y, splits):
    """One search on the stored folds, scored on the MAE, train scores kept."""
    common = {
        "cv": splits,
        "scoring": "neg_mean_absolute_error",
        "return_train_score": True,
        "refit": False,
        "n_jobs": -1,
    }
    if method == "grid":
        return GridSearchCV(pipeline, space, **common)
    seed = get_settings().random_seed
    return RandomizedSearchCV(pipeline, space, n_iter=BUDGET, random_state=seed, **common)


def _fold_columns(results) -> list[str]:
    return sorted(k for k in results if k.startswith("split") and k.endswith("_test_score"))


def ranking(search, top: int = 5) -> pd.DataFrame:
    """The candidates by MAE (days, lower first), spread between folds (n − 1), train / CV gap."""
    results = pd.DataFrame(search.cv_results_)
    table = pd.DataFrame(
        {
            "MAE (CV, jours)": -results["mean_test_score"],
            "écart type": results[_fold_columns(search.cv_results_)].std(axis=1, ddof=1),
            "MAE (données vues)": -results["mean_train_score"],
            "écart CV − vues": results["mean_train_score"] - results["mean_test_score"],
            "réglage": results["params"].map(
                lambda p: {k.removeprefix("model__"): v for k, v in p.items()}
            ),
        }
    )
    return table.sort_values("MAE (CV, jours)").head(top)


def best_fold_scores(search) -> pd.DataFrame:
    """The per-fold MAE of the best candidate, in the shape of ``regression_scores``."""
    results = search.cv_results_
    best = int(np.argmax(results["mean_test_score"]))
    folds = [-results[f"split{i}_test_score"][best] for i in range(len(_fold_columns(results)))]
    return pd.DataFrame({"mae": folds}, index=pd.RangeIndex(1, len(folds) + 1, name="fold"))


def best_setting(search) -> dict:
    """The parameters of the best candidate, as given to ``set_params``."""
    return search.cv_results_["params"][int(np.argmax(search.cv_results_["mean_test_score"]))]


def simplest_within_one_std(results: dict[str, pd.DataFrame], measure: str = "mae") -> str:
    """The simplest family whose mean error is at most the best mean plus the best's spread."""
    means = {name: scores[measure].mean() for name, scores in results.items()}
    best = min(means, key=means.get)
    ceiling = means[best] + results[best][measure].std()
    return next(name for name in COMPLEXITY_ORDER if name in means and means[name] <= ceiling)


def paired_mae_gain(with_variable: pd.DataFrame, without: pd.DataFrame) -> dict:
    """Days of MAE saved by keeping a variable, fold by fold, and the spread of the differences."""
    difference = without["mae"] - with_variable["mae"]
    return {"gain": float(difference.mean()), "spread": float(difference.std())}


# Variables left out of the delay model (P4.17), each by the rule of P4.08 read on the MAE: the
# three decoys of the risk model and the six enrichment features. Removing all nine lowers the MAE.
DROPPED_FOR_DELAY = (
    "couleur_logo",
    "jour_referencement",
    "region_siege",
    "ratio_volume_ca",
    "panier_moyen_keur",
    "certif_exigee_absente",
    "criticite",
    "sante_x_dependance",
    "ecart_defaut_qualite_categorie",
)
RETAINED_ALPHA = 12.742749857031322  # best of the 20-value grid np.logspace(-3, 3, 20)


def delay_pipeline() -> Pipeline:
    """The delay model retained in section 9.8: ridge on the scaled inputs, nine variables out,
    predictions kept within the range of the brief."""
    return Pipeline(
        [
            ("prepare", build_preparation(scale=True, exclude=DROPPED_FOR_DELAY)),
            ("model", BoundedRegressor(Ridge(alpha=RETAINED_ALPHA))),
        ]
    )
