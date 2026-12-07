"""The model retained at the end of section 9, before it is refitted and saved (P4.19).

A logistic regression with an L1 penalty, the simplified preparation of section 9.1, and **no class
weighting**: weighted, it ranked the panel as well but announced probabilities far too high (mean
0.40 for 24 % at risk); unweighted, its probabilities match the observed frequencies (P4.11). The
penalty strength comes from the grid of section 9.2, replayed without weighting: same best setting.
The three decoys are left out since P4.16 (replayed without them: same best setting again);
``keep_decoys`` rebuilds the model of sections 9.4 and 9.5, measured before that decision.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from risque_fournisseur.config import get_settings
from risque_fournisseur.preparation import DROPPED_DECOYS, DROPPED_ENRICHMENT, build_preparation

C = 0.06951927961775606  # best of the 40-candidate grid (np.logspace(-3, 2, 20), L1 and L2)
L1_RATIO = 1.0  # L1 penalty


def retained_pipeline(keep_decoys: bool = False) -> Pipeline:
    # liblinear shuffles the rows with an L1 penalty: without a seed, two fits differ (1e-4)
    seed = get_settings().random_seed
    model = LogisticRegression(
        C=C, l1_ratio=L1_RATIO, solver="liblinear", max_iter=5000, random_state=seed
    )
    excluded = DROPPED_ENRICHMENT if keep_decoys else DROPPED_ENRICHMENT + DROPPED_DECOYS
    preparation = build_preparation(scale=True, exclude=excluded)
    return Pipeline([("prepare", preparation), ("model", model)])
