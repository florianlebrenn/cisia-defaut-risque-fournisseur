"""From a ranking to decisions: audits, then monitoring, and what they cost and save (P4.12).

The graduated response of the hypotheses: the suppliers with the largest **expected loss**
(probability of risk x impact of their category) are audited (rule A, a rank fixed by the audit
capacity H1); the next ones are monitored by the buyers (rule B, up to the monitoring capacity H8,
manual or automated). The impact of an at-risk supplier is its expected miss cost: about 1 M EUR in
a critical category, where a rupture may stop a line, much less elsewhere (H10). An audit avoids a
share H6 of it, monitoring a share H7. Everything is computed on the out-of-fold predictions of the
training set: the test is never read.

The return on investment is **incremental** (H19, plan 029): without the tool, the buyers already
pick the same number of audits, modelled as random; only the losses avoided beyond that reference,
and the costs that the tool adds (monitoring, its setup, the tool itself), are counted.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from risque_fournisseur.config import Hypotheses


@dataclass(frozen=True)
class Outcome:
    audited: int
    monitored: int
    at_risk_audited: int
    at_risk_monitored: int
    critical_at_risk_audited: int
    at_risk_total: int
    action_cost: float
    avoided_loss: float
    expected_loss_without_tool: float
    audit_cost: float
    avoided_loss_current_practice: float

    @property
    def net_gain(self) -> float:
        return self.avoided_loss - self.action_cost

    @property
    def remaining_loss(self) -> float:
        return self.expected_loss_without_tool - self.avoided_loss

    @property
    def incremental_avoided_loss(self) -> float:
        """Losses avoided beyond the current practice (H19): same audits, picked by the buyers."""
        return self.avoided_loss - self.avoided_loss_current_practice

    @property
    def incremental_cost(self) -> float:
        """Costs the tool adds: monitoring and its setup; the audits are done anyway."""
        return self.action_cost - self.audit_cost

    def incremental_roi(self, tool_cost_eur: float) -> float:
        """(Incremental avoided loss - incremental costs) / incremental costs, tool included."""
        cost = self.incremental_cost + tool_cost_eur
        return (self.incremental_avoided_loss - cost) / cost

    def break_even_tool_cost(self) -> float:
        """Yearly spending on the tool and on uncounted action plans at which the ROI falls to 0.

        The break-even point of the course: beyond it, the tool loses money. Read as a margin for
        what the ROI does not count (action plans after an audit, cost overruns).
        """
        return self.incremental_avoided_loss - self.incremental_cost


def impact(
    critical, hypotheses: Hypotheses, rupture_rates: dict[bool, float], scenario: str = "central"
) -> np.ndarray:
    """Expected miss cost of each supplier if it is at risk, from its category's criticality."""
    cost = {
        flag: hypotheses.expected_miss_cost_eur(rate, critical=flag, scenario=scenario)
        for flag, rate in rupture_rates.items()
    }
    return np.where(np.asarray(critical, dtype=bool), cost[True], cost[False])


def priority_order(risk, impacts, rank_by: str = "expected_loss") -> np.ndarray:
    """Positions from the first supplier to act on to the last."""
    risk = np.asarray(risk, dtype=float)
    key = risk * impacts if rank_by == "expected_loss" else risk
    return np.argsort(-key, kind="stable")


def evaluate(
    y,
    risk,
    critical,
    hypotheses: Hypotheses,
    rupture_rates: dict[bool, float],
    audit_share: float,
    monitoring_share: float = 0.0,
    regime: str = "manual",
    scenario: str = "central",
    panel_size: int | None = None,
    rank_by: str = "expected_loss",
) -> Outcome:
    """Audit the first ``audit_share`` of the priority order, monitor the next ``monitoring_share``.

    Counts and euros are scaled to ``panel_size`` suppliers (default: the evaluated set); the setup
    cost of automated monitoring is a fixed cost per review, added once, not scaled. The current
    practice (H19) audits as many suppliers at random, without monitoring: its avoided loss is the
    exact expectation, the audited share of every loss times the audit effectiveness.
    """
    if hypotheses.current_audit_selection != "random":
        raise ValueError(f"Unknown current practice: {hypotheses.current_audit_selection}")
    y = np.asarray(y, dtype=int)
    critical = np.asarray(critical, dtype=bool)
    impacts = impact(critical, hypotheses, rupture_rates, scenario)
    order = priority_order(risk, impacts, rank_by)
    n = len(y)
    k, m = round(audit_share * n), round(monitoring_share * n)
    audited, monitored = order[:k], order[k : k + m]
    scale = (panel_size or n) / n
    losses = y * impacts  # expected loss of each supplier at risk, 0 for the others
    audit_effectiveness = getattr(hypotheses.audit_effectiveness, scenario)
    avoided = audit_effectiveness * losses[audited].sum()
    avoided += getattr(hypotheses.monitoring_effectiveness, scenario) * losses[monitored].sum()
    current_practice = audit_effectiveness * k / n * losses.sum()
    audit_cost = k * getattr(hypotheses.audit_cost_eur, scenario)
    cost = audit_cost
    cost += m * hypotheses.monitoring_cost_eur(regime, scenario)
    automated = m and regime == "automated"
    setup = getattr(hypotheses.automation_setup_cost_eur, scenario) if automated else 0
    return Outcome(
        audited=round(k * scale),
        monitored=round(m * scale),
        at_risk_audited=round(y[audited].sum() * scale),
        at_risk_monitored=round(y[monitored].sum() * scale),
        critical_at_risk_audited=round((y & critical)[audited].sum() * scale),
        at_risk_total=round(y.sum() * scale),
        action_cost=cost * scale + setup,
        avoided_loss=avoided * scale,
        expected_loss_without_tool=losses.sum() * scale,
        audit_cost=audit_cost * scale,
        avoided_loss_current_practice=current_practice * scale,
    )


def audit_cost_curve(
    y,
    risk,
    critical,
    hypotheses: Hypotheses,
    rupture_rates: dict[bool, float],
    panel_size: int,
    scenario: str = "central",
    rank_by: str = "expected_loss",
) -> pd.DataFrame:
    """Total cost (audits + remaining losses) for every number of audits, scaled to the panel."""
    y = np.asarray(y, dtype=int)
    impacts = impact(critical, hypotheses, rupture_rates, scenario)
    order = priority_order(risk, impacts, rank_by)
    scale = panel_size / len(y)
    saved = getattr(hypotheses.audit_effectiveness, scenario) * (y * impacts)[order]
    avoided = np.concatenate([[0.0], np.cumsum(saved)])
    audits = np.arange(len(y) + 1)
    total = audits * getattr(hypotheses.audit_cost_eur, scenario) + (y * impacts).sum() - avoided
    return pd.DataFrame({"audits": audits * scale, "total_cost": total * scale})
