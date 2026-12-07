"""Score suppliers with the final risk model: one supplier, or a whole panel (P5.01, plans/017).

The notebook, the API and the scheduled scoring of the panel call this module, so a supplier gets
the same score everywhere. The input is a **cleaned** supplier (``Supplier``): the model inputs
only, typed and bounded; any other field is refused, a leak such as ``mise_en_defaut_effective``
included. The miss costs that turn a probability into an expected loss are read from the model's
metadata (the decision rule travels with the model); the criticality of each purchase category is
read from the referential of the brief.

A single supplier gets a probability and an expected loss. Whether it is audited depends on its
rank in the whole panel, so the measure (audit, monitoring, none) is given by ``score_panel`` only.

The same supplier also gets an expected delivery delay (``DelayEstimator``, plan 027): the secondary
model reads the same 17 inputs. The delay is rounded to the day and always travels with its typical
error, read from the model's metadata: a challenger brings its own.

The risk score also travels with its factors (``Scorer.explain``, plan 031): the variables that
weigh most for this supplier, read against the training means saved next to the model.
"""

import csv
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.pipeline import Pipeline

from risque_fournisseur import factors, final
from risque_fournisseur.categories import COMMENT_THEMES, SUPPLIER_CATALOGUES
from risque_fournisseur.decision import priority_order
from risque_fournisseur.paths import get_data_dir

REFERENTIAL = "referentiel_categorie_achat.csv"
DELAY_WARNING = (
    "indicatif : les délais longs sont sous-estimés ; ne fixe pas seul un stock de sécurité"
)
CRITICAL = "Elevee"
MEASURES = ("audit", "surveillance", "aucune")


def _literal(values):
    return Literal.__getitem__(tuple(values))


Size = _literal(SUPPLIER_CATALOGUES["taille_fournisseur"].values)
Category = _literal(SUPPLIER_CATALOGUES["categorie_achat"].values)
Country = _literal(SUPPLIER_CATALOGUES["pays_siege"].values)
Theme = _literal(COMMENT_THEMES.values)


class Supplier(BaseModel):
    """One cleaned supplier, as the model reads it: the 17 inputs, in the order of the metadata.

    Bounds are those of the definitions (scores and shares out of 100, counts and amounts
    positive), not the ranges observed in training: a new supplier outside them is still valid.
    Seven inputs may be empty, as in the data; the pipeline imputes them with training medians.
    """

    model_config = ConfigDict(extra="forbid")

    sante_financiere_note: float | None = Field(ge=0, le=100)
    dependance_ca_pct: float | None = Field(ge=0, le=100)
    retards_livraison_passes_pct: float | None = Field(ge=0, le=100)
    taux_defaut_qualite_pct: float | None = Field(ge=0, le=100)
    note_audit_fournisseur: float | None = Field(ge=0, le=100)
    capacite_production: float | None = Field(ge=0, le=100)
    chiffre_affaires_keur: float = Field(gt=0)
    volume_annuel_keur: float | None = Field(ge=0)
    nb_litiges_12m: int = Field(ge=0)
    nb_commandes_12m: int = Field(ge=0)
    delai_paiement_convenu_jours: int = Field(ge=0, le=365)
    anciennete_calculee_ans: float = Field(ge=0, le=100)
    taille_fournisseur: Size
    categorie_achat: Category
    pays_siege: Country
    commentaire_theme: Theme
    certifie_iso: bool


INPUTS = tuple(Supplier.model_fields)


def read_criticality() -> dict[str, str]:
    """Purchase category -> criticality (Faible, Moyenne, Elevee), from the brief's referential."""
    with (get_data_dir() / REFERENTIAL).open(encoding="utf-8-sig", newline="") as handle:
        return {row["categorie_achat"]: row["criticite"] for row in csv.DictReader(handle)}


def suppliers_from_features(features: pd.DataFrame) -> list[Supplier]:
    """Gold features (one row per supplier) -> validated suppliers; empty values become None."""
    rows = features[list(INPUTS)].astype(object).where(features[list(INPUTS)].notna(), None)
    return [Supplier.model_validate(row) for row in rows.to_dict(orient="records")]


def model_frame(pipeline: Pipeline, suppliers: list[Supplier]) -> pd.DataFrame:
    """A pipeline's input table: the 17 inputs, plus empty columns for those it drops."""
    table = pd.DataFrame([s.model_dump() for s in suppliers], columns=list(INPUTS))
    table["certifie_iso"] = table["certifie_iso"].astype(int)
    for column in pipeline.feature_names_in_:
        if column not in table:
            table[column] = np.nan  # dropped by the pipeline (decoys, removed enrichment)
    return table[list(pipeline.feature_names_in_)]


@dataclass(frozen=True)
class DelayEstimator:
    """The saved delay model (secondary target, section 9.8): expected delivery time in days."""

    pipeline: Pipeline
    metadata: dict

    @classmethod
    def load(cls, name: str = final.DELAY) -> "DelayEstimator":
        """The saved delay model, its hash checked."""
        return cls(*final.load_final(name))

    @property
    def model(self) -> dict:
        return {"name": self.metadata["name"], "sha256": self.metadata["sha256"]}

    def days(self, suppliers: list[Supplier]) -> np.ndarray:
        """Expected delivery time, full precision, within the bounds of the brief."""
        return self.pipeline.predict(model_frame(self.pipeline, suppliers))

    def estimate(self, supplier: Supplier) -> dict:
        """One supplier: delay rounded to the day, with its typical error and the model."""
        return {
            "expected_days": round(float(self.days([supplier])[0])),
            "typical_error_days": round(self.metadata["cv"]["mae"][0]),
            "bounds_days": list(self.metadata["bounds_days"]),
            "warning": DELAY_WARNING,
            "model": self.model,
        }


@dataclass(frozen=True)
class Scorer:
    pipeline: Pipeline
    metadata: dict
    criticality: dict[str, str]
    reference: dict | None = None  # training means for the factors (plan 031)

    @classmethod
    def load(cls, name: str = final.RISK) -> "Scorer":
        """The saved final model (its hash checked), its factor reference and the referential."""
        pipeline, metadata = final.load_final(name)
        reference = factors.read_reference(final.get_model_dir(name), metadata["sha256"])
        return cls(pipeline, metadata, read_criticality(), reference)

    @property
    def model(self) -> dict:
        return {"name": self.metadata["name"], "sha256": self.metadata["sha256"]}

    def frame(self, suppliers: list[Supplier]) -> pd.DataFrame:
        return model_frame(self.pipeline, suppliers)

    def probability(self, suppliers: list[Supplier]) -> np.ndarray:
        return self.pipeline.predict_proba(self.frame(suppliers))[:, 1]

    def miss_cost(self, categories) -> np.ndarray:
        """Expected cost of missing an at-risk supplier, by the criticality of its category."""
        costs = self.metadata["decision_rule"]["miss_cost_eur"]
        critical = np.array([self.criticality[c] == CRITICAL for c in categories])
        return np.where(critical, costs["critical"], costs["other"])

    def score(self, supplier: Supplier) -> dict:
        """One supplier: probability, criticality, miss cost, expected loss, model."""
        probability = float(self.probability([supplier])[0])
        miss = float(self.miss_cost([supplier.categorie_achat])[0])
        return {
            "probability": probability,
            "criticite": self.criticality[supplier.categorie_achat],
            "miss_cost_eur": miss,
            "expected_loss_eur": probability * miss,
            "model": self.model,
        }

    def explain(self, supplier: Supplier) -> dict:
        """The factors of one supplier: main ones up to 80 % of the explanation, at least 3."""
        if self.reference is None:
            raise ValueError("no factor reference loaded with the model")
        grouped, _ = factors.weights(self.pipeline, self.reference, self.frame([supplier]))
        return factors.describe(grouped.iloc[0], supplier.model_dump(), self.reference)

    def card(self) -> dict:
        """The model in brief (plan 033): validation, global factors, estimated carbon.

        The same answer for one model on every call: nothing here depends on the panel of the day.
        """
        if self.reference is None or "global" not in self.reference:
            raise ValueError("no global factors in the factor reference")
        cv, cost = self.metadata["cv"], self.metadata["cost"]
        return {
            "model": self.model,
            "training": {
                "rows": self.metadata["training_rows"],
                "cv_pr_auc": [round(v, 3) for v in cv["pr_auc"]],
                "cv_roc_auc": [round(v, 3) for v in cv["roc_auc"]],
            },
            "global_explanation": {
                "computed_on_rows": self.reference["global"]["rows"],
                "method": "mean absolute weight of each variable over the training suppliers "
                "(exact for a linear model); a share and a direction, never a weight",
                **factors.describe_global(self.reference),
            },
            "carbon": {
                "estimated": True,
                "refit_seconds": round(cost["seconds"], 3),
                "refit_micrograms_co2": round(1e6 * cost["grams_co2"], 3),
                "scoring_rows": cost["scored_rows"],
                "scoring_seconds": round(cost["scoring_seconds"], 4),
                "method": f"CodeCarbon, {cost['cpu_method']}, reference {cost['reference_watts']} W"
                + (" (generic)" if cost["generic_reference"] else ""),
                "country": cost["country"],
            },
        }

    def explain_panel(self, features: pd.DataFrame) -> pd.DataFrame:
        """The main factors of every supplier of a panel, one line each, for the review list."""
        if self.reference is None:
            raise ValueError("no factor reference loaded with the model")
        suppliers = suppliers_from_features(features)
        grouped, _ = factors.weights(self.pipeline, self.reference, self.frame(suppliers))
        rows = []
        for (_, row), supplier in zip(grouped.iterrows(), suppliers, strict=True):
            described = factors.describe(row, supplier.model_dump(), self.reference)
            main = [f for f in described["factors"] if f["main"]]
            rows.append(
                {
                    "main_factors": " ; ".join(
                        f"{f['label']} ({'+' if f['direction'] == factors.UP else '-'})"
                        for f in main
                    ),
                    "n_main_factors": described["n_main_factors"],
                    "share_explained_by_main_factors_pct": described[
                        "share_explained_by_main_factors_pct"
                    ],
                }
            )
        return pd.DataFrame(rows, index=features.index)

    def score_panel(self, features: pd.DataFrame, regime: str = "manual") -> pd.DataFrame:
        """A whole panel: rank by expected loss, audit within capacity, then monitor (section 9.5).

        Capacities are those of a 5 000-supplier review, scaled to the panel size.
        """
        suppliers = suppliers_from_features(features)
        probability = self.probability(suppliers)
        categories = [s.categorie_achat for s in suppliers]
        miss = self.miss_cost(categories)
        order = priority_order(probability, miss)
        rule = self.metadata["decision_rule"]
        n = len(suppliers)
        audits = round(rule["audit_share"] * n)
        monitored = round(rule["monitoring_capacity"][regime] / rule["panel_size"] * n)
        rank = np.empty(n, dtype=int)
        rank[order] = np.arange(1, n + 1)
        # object dtype: a fixed-width string array would cut "surveillance" to the width of "aucune"
        measure = np.full(n, MEASURES[2], dtype=object)
        measure[rank <= audits] = MEASURES[0]
        measure[(rank > audits) & (rank <= audits + monitored)] = MEASURES[1]
        return pd.DataFrame(
            {
                "probability": probability,
                "criticite": [self.criticality[c] for c in categories],
                "expected_loss_eur": probability * miss,
                "rank": rank,
                "measure": measure,
            },
            index=features.index,
        )


def audit_cutoff(panel: pd.DataFrame) -> float:
    """Expected loss of the last audited supplier: above it, a supplier would have been audited."""
    return float(panel.loc[panel["measure"] == MEASURES[0], "expected_loss_eur"].min())


def panel_summary(panel: pd.DataFrame, model: dict, gold: str, regime: str) -> dict:
    """What the API needs from the last panel scoring: cut-offs and counts, no identifier."""
    monitored = panel.loc[panel["measure"] == MEASURES[1], "expected_loss_eur"]
    counts = panel["measure"].value_counts().reindex(MEASURES, fill_value=0)
    return {
        "model": model,
        "gold": gold,
        "scored_at": datetime.now(UTC).isoformat(timespec="seconds"),  # freshness SLI (P5.11)
        "suppliers": len(panel),
        "regime": regime,
        "counts": {measure: int(count) for measure, count in counts.items()},
        "audit_cutoff_eur": audit_cutoff(panel),
        "monitoring_cutoff_eur": float(monitored.min()) if len(monitored) else None,
    }


def indicative_measure(expected_loss: float, summary: dict) -> str:
    """Where a supplier would have fallen at the last panel scoring; the buyer decides."""
    if expected_loss >= summary["audit_cutoff_eur"]:
        return MEASURES[0]
    monitoring = summary["monitoring_cutoff_eur"]
    if monitoring is not None and expected_loss >= monitoring:
        return MEASURES[1]
    return MEASURES[2]
