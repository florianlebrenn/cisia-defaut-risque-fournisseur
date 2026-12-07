"""Model inputs and their preparation, learned on the training part of each fold (plans/008).

``make_inputs`` is the third lock against leaks (after the gold schema and the gold build): it
refuses any forbidden column. ``build_preparation`` returns a ``ColumnTransformer`` meant to sit in
a ``Pipeline`` with the model, so that cross-validation refits every learned value (medians,
category means) on the training part of each fold only. Categorical modalities and their order come
from the frozen catalogue v1, never from the data seen.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from risque_fournisseur.categories import (
    COMMENT_THEMES,
    REFERENTIAL_CATALOGUES,
    SUPPLIER_CATALOGUES,
)
from risque_fournisseur.dates import WEEKDAYS_FR
from risque_fournisseur.features import FORBIDDEN_FEATURES

NUMERIC = (
    "sante_financiere_note",
    "dependance_ca_pct",
    "retards_livraison_passes_pct",
    "taux_defaut_qualite_pct",
    "note_audit_fournisseur",
    "capacite_production",
    "chiffre_affaires_keur",
    "volume_annuel_keur",
    "nb_litiges_12m",
    "nb_commandes_12m",
    "delai_paiement_convenu_jours",
    "anciennete_calculee_ans",
    "ratio_volume_ca",
    "panier_moyen_keur",
)
ORDINAL = {
    "taille_fournisseur": SUPPLIER_CATALOGUES["taille_fournisseur"].values,
    "criticite": REFERENTIAL_CATALOGUES["criticite"].values,
}
NOMINAL = {
    "categorie_achat": SUPPLIER_CATALOGUES["categorie_achat"].values,
    "pays_siege": SUPPLIER_CATALOGUES["pays_siege"].values,
    "commentaire_theme": COMMENT_THEMES.values,
    "couleur_logo": SUPPLIER_CATALOGUES["couleur_logo"].values,
    "region_siege": SUPPLIER_CATALOGUES["region_siege"].values,
    "jour_referencement": WEEKDAYS_FR,
}
BOOLEAN = ("certifie_iso", "certif_exigee_absente")
INPUTS = (*NUMERIC, *ORDINAL, *NOMINAL, *BOOLEAN)
# Enrichment features removed from the model at P4.08: their gain in PR-AUC did not beat the spread
# of the paired differences (rule written before the measure). Sections 8.5 to 8.8 keep them: their
# numbers were measured with the full preparation. The criticality stays in use for the impact.
DROPPED_ENRICHMENT = (
    "ratio_volume_ca",
    "panier_moyen_keur",
    "certif_exigee_absente",
    "criticite",
    "ecart_defaut_qualite_categorie",
)
# Decoys removed from the model at P4.16 (kept until then, decision of P3.04): refitted without
# each one, the model loses nothing beyond the spread of the paired differences (rule of P4.08).
# Sections 9.4 and 9.5 keep them: their numbers were measured before the decision.
DROPPED_DECOYS = ("couleur_logo", "jour_referencement", "region_siege")
UNKNOWN_ORDINAL = -1  # a modality outside the catalogue (the silver stops on one: never expected)


class LeakError(ValueError):
    """A forbidden column reached the model inputs."""


def make_inputs(features: pd.DataFrame) -> pd.DataFrame:
    """The model inputs, in a fixed order; refuses any forbidden column (third lock, plans/004)."""
    leaked = set(FORBIDDEN_FEATURES) & set(features.columns)
    if leaked:
        raise LeakError(f"forbidden columns among the model inputs: {sorted(leaked)}")
    inputs = features[list(INPUTS)].copy()
    inputs[list(BOOLEAN)] = inputs[list(BOOLEAN)].astype(int)
    return inputs


class HealthDependence(BaseEstimator, TransformerMixin):
    """Financial health x dependence, each imputed by its median learned on the training part."""

    def fit(self, X, y=None):
        self.medians_ = X.median()
        return self

    def transform(self, X):
        filled = X.fillna(self.medians_)
        return pd.DataFrame(
            {"sante_x_dependance": filled.iloc[:, 0] * filled.iloc[:, 1]}, index=X.index
        )

    def get_feature_names_out(self, input_features=None):
        return np.array(["sante_x_dependance"])


class CategoryGap(BaseEstimator, TransformerMixin):
    """Quality defect rate minus the mean of its purchase category, learned on the training part.

    X holds the defect rate then the category. A category unseen in training falls back on the
    overall mean; an empty rate stays empty (imputed downstream).
    """

    def fit(self, X, y=None):
        rate, category = X.iloc[:, 0], X.iloc[:, 1]
        self.means_ = rate.groupby(category).mean()
        self.overall_ = rate.mean()
        return self

    def transform(self, X):
        rate, category = X.iloc[:, 0], X.iloc[:, 1]
        reference = category.map(self.means_).astype(float).fillna(self.overall_)
        return pd.DataFrame({"ecart_defaut_qualite_categorie": rate - reference}, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return np.array(["ecart_defaut_qualite_categorie"])


def _then_scale(steps: list, scale: bool) -> Pipeline:
    return Pipeline([*steps, ("scale", StandardScaler())] if scale else steps)


def build_preparation(
    scale: bool = False,
    learned: bool = True,
    extra: tuple[str, ...] = (),
    exclude: tuple[str, ...] = (),
) -> ColumnTransformer:
    """The preparation of the inputs; ``scale`` for linear models, ``learned`` for D5 features.

    ``extra`` passes more numeric columns through: it exists only for the leak demonstration
    (section 8.5), whose inputs are built by hand, never by ``make_inputs``. ``exclude`` leaves out
    inputs or learned features by name, to measure what each one brings (section 9.1).
    """
    numeric = [c for c in NUMERIC if c not in exclude]
    ordinal = {c: v for c, v in ORDINAL.items() if c not in exclude}
    nominal = {c: v for c, v in NOMINAL.items() if c not in exclude}
    boolean = [c for c in BOOLEAN if c not in exclude]
    impute = SimpleImputer(strategy="median", add_indicator=True)
    branches = [("numeric", _then_scale([("impute", impute)], scale), numeric)]
    if ordinal:
        encoder = OrdinalEncoder(
            categories=[list(v) for v in ordinal.values()],
            handle_unknown="use_encoded_value",
            unknown_value=UNKNOWN_ORDINAL,
        )
        branches.append(("ordinal", _then_scale([("encode", encoder)], scale), list(ordinal)))
    if nominal:
        one_hot = OneHotEncoder(
            categories=[list(v) for v in nominal.values()],
            handle_unknown="ignore",
            sparse_output=False,
        )
        branches.append(("nominal", one_hot, list(nominal)))
    if boolean:
        branches.append(("boolean", "passthrough", boolean))
    if extra:
        branches.append(("extra", _then_scale([("keep", "passthrough")], scale), list(extra)))
    if learned and "sante_x_dependance" not in exclude:
        branches.append(
            (
                "health_dependence",
                _then_scale([("product", HealthDependence())], scale),
                ["sante_financiere_note", "dependance_ca_pct"],
            )
        )
    if learned and "ecart_defaut_qualite_categorie" not in exclude:
        gap = [("gap", CategoryGap()), ("impute", SimpleImputer(strategy="median"))]
        gap_inputs = ["taux_defaut_qualite_pct", "categorie_achat"]
        branches.append(("category_gap", _then_scale(gap, scale), gap_inputs))
    return ColumnTransformer(branches, verbose_feature_names_out=False).set_output(
        transform="pandas"
    )
