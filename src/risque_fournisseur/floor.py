"""Non-regression floor of the risk model (P5.16): a model below it never ships.

Every threshold was written before the test was read (section 2 and plan 011) or measured on the
best simple rule (section 9.9): the floor can only reject a model, it never chooses one. It runs on
the frozen test set (1 000 suppliers), already read once: no setting is ever tuned on it.
"""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

AUDIT_SHARE = 330 / 5000  # H1 on a 5 000-supplier panel: 66 audits on the 1 000 of the test
FLOOR = {
    "pr_auc_min": 0.68,  # low end of the benchmark written before reading the test (plan 011)
    "pr_auc_rule": 0.609,  # best simple rule on the test: the model must beat it (R2)
    "roc_auc_rule": 0.778,  # same, ROC AUC (R2)
    "roc_auc_leak": 0.95,  # above, suspicion of leak (R3)
    # R3, second trigger (P4.04): a partial leak scored 0.947 of ROC AUC, under 0.95, but its top
    # of the ranking made no error at all; a perfect precision among the audited is suspicious too
    "precision_at_k_leak": 1.0,
    "precision_at_k": 0.48,  # twice the prevalence among the audited (R1)
}


def check_floor(pipeline, X, y) -> dict:
    """Metrics of ``pipeline`` on (X, y), and the list of floor rules it breaks."""
    y = np.asarray(y, dtype=int)
    score = pipeline.predict_proba(X)[:, 1]
    k = round(AUDIT_SHARE * len(y))
    top = np.argsort(-score, kind="stable")[:k]
    metrics = {
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "precision_at_k": float(y[top].mean()),
    }
    failures = []
    if metrics["pr_auc"] < FLOOR["pr_auc_min"]:
        failures.append("PR-AUC under the written benchmark")
    if metrics["pr_auc"] <= FLOOR["pr_auc_rule"] or metrics["roc_auc"] <= FLOOR["roc_auc_rule"]:
        failures.append("does not beat the best simple rule (R2)")
    if metrics["roc_auc"] >= FLOOR["roc_auc_leak"]:
        failures.append("ROC AUC too high: suspected leak (R3)")
    if metrics["precision_at_k"] >= FLOOR["precision_at_k_leak"]:
        failures.append("precision at K of 100 %: suspected partial leak (R3)")
    if metrics["precision_at_k"] < FLOOR["precision_at_k"]:
        failures.append("precision of the audits under twice the prevalence (R1)")
    return {"metrics": metrics, "failures": failures, "passed": not failures}
