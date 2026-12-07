"""Business features of the gold layer, and their catalogue (P3.06).

Only features computed row by row, or joined from the referential, live here: the same calculation
whatever split a supplier lands in. Anything learned from the data (medians, category means,
encodings, the health x dependence product after imputation) belongs to the model pipeline and is
refitted on the training set of each fold. ``CATALOGUE`` is the single source of truth: the
notebook, the gold plan and the model card read it, none of them retypes it.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Feature:
    name: str
    source: str
    computation: str
    location: str  # "gold" (row by row) or "pipeline" (learned on the training set)
    known_at_decision: bool
    rationale: str


CATALOGUE = (
    Feature(
        "ratio_volume_ca",
        "silver_supplier",
        "volume_annuel_keur / chiffre_affaires_keur",
        "gold",
        True,
        "dépendance mesurée, à confronter à la dépendance déclarée",
    ),
    Feature(
        "panier_moyen_keur",
        "silver_supplier",
        "volume_annuel_keur / nb_commandes_12m",
        "gold",
        True,
        "commandes rares et grosses : relation plus fragile",
    ),
    Feature(
        "certif_exigee_absente",
        "silver_supplier + référentiel",
        "exigence_certif de la catégorie et fournisseur non certifié",
        "gold",
        True,
        "écart à la règle de la catégorie (A11)",
    ),
    Feature(
        "criticite",
        "référentiel",
        "jointure sur categorie_achat (ordinale : Faible < Moyenne < Elevee)",
        "gold",
        True,
        "gravité d'une rupture dans la catégorie ; sert surtout à l'impact",
    ),
    Feature(
        "sante_x_dependance",
        "silver_supplier",
        "santé financière x dépendance, après imputation",
        "pipeline",
        True,
        "interaction confirmée (section 6.7) : la dépendance pèse sur les fragiles",
    ),
    Feature(
        "ecart_defaut_qualite_categorie",
        "silver_supplier",
        "taux de défauts qualité - moyenne de la catégorie apprise sur le train",
        "pipeline",
        True,
        "un fournisseur pire que ses pairs (décision de P2.10)",
    ),
)


COLUMN_LABELS = {
    "name": "variable",
    "source": "source",
    "computation": "calcul",
    "location": "emplacement",
    "known_at_decision": "connue à la décision",
    "rationale": "raison métier",
}


# Never a model input (plans/004, section 5): checked by the schema test, the gold build and X.
FORBIDDEN_FEATURES = (
    "fournisseur_id",
    "fournisseur_key",
    "code_acheteur",
    "commentaire_acheteur",
    "risque_defaut",
    "delai_livraison_moyen_jours",
    "mise_en_defaut_effective",
    "incident_rupture_constate",
    "confidence_score",
    "split",
    "cv_fold",
)


def catalogue_frame() -> pd.DataFrame:
    """The catalogue as a table with French headers, for the notebook and the documents."""
    frame = pd.DataFrame([vars(f) for f in CATALOGUE]).rename(columns=COLUMN_LABELS)
    return frame.set_index("variable")


def gold_features(known: pd.DataFrame, categories: pd.DataFrame) -> pd.DataFrame:
    """Add the row-by-row features of the catalogue to the suppliers known at the review.

    ``categories`` is the referential indexed by ``categorie_achat``. A division by an empty or zero
    value gives NaN (left to the pipeline's imputation), never an infinite value.
    """
    referential = categories[["criticite", "exigence_certif"]]
    out = known.join(referential, on="categorie_achat", validate="many_to_one")
    if out["criticite"].isna().any():
        raise ValueError("supplier category missing from the referential")
    out["ratio_volume_ca"] = out["volume_annuel_keur"] / out["chiffre_affaires_keur"]
    orders = out["nb_commandes_12m"].astype(float).replace(0, np.nan)
    out["panier_moyen_keur"] = out["volume_annuel_keur"] / orders
    out["certif_exigee_absente"] = out["exigence_certif"] & ~out["certifie_iso"]
    return out.drop(columns="exigence_certif")
