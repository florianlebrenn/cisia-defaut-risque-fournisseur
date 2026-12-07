"""Frozen, versioned catalogues for the categorical columns.

A code is the index of its label in ``values``, written once by hand and never recomputed from the
data seen (``factorize`` or ``LabelEncoder().fit()`` would change codes when a value appears or
disappears). Ordinal catalogues list labels in business order, never in alphabetical order. An
empty value or a value outside the catalogue gives ``None``; it is counted, never given a new code.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

import pandas as pd


def normalise(raw: str) -> str:
    """Trim, collapse inner spaces and casefold: '  Prestations IT ' -> 'prestations it'."""
    return " ".join(raw.split()).casefold()


@dataclass(frozen=True)
class CategoryMap:
    column: str
    values: tuple[str, ...]  # canonical labels; the code of a label is its index
    ordinal: bool
    version: str = "v1"
    aliases: Mapping[str, str] = field(default_factory=dict)  # normalised raw -> canonical label
    rationale: str = ""

    def _lookup(self) -> dict[str, str]:
        return {normalise(v): v for v in self.values} | dict(self.aliases)

    def canonical(self, raw: str) -> str | None:
        """Canonical label of a raw value, or None if empty or outside the catalogue."""
        key = normalise(raw)
        return self._lookup().get(key) if key else None

    def encode(self, raw: str) -> int | None:
        label = self.canonical(raw)
        return None if label is None else self.values.index(label)


SUPPLIER_CATALOGUES = {
    "categorie_achat": CategoryMap(
        column="categorie_achat",
        values=(
            "Matieres premieres",
            "Composants electroniques",
            "Emballages",
            "Prestations IT",
            "Transport / logistique",
            "Equipements industriels",
            "Fournitures de bureau",
            "Maintenance / services",
            "Sous-traitance production",
        ),
        ordinal=False,
        rationale="nominal; order of the purchase category referential",
    ),
    "pays_siege": CategoryMap(
        column="pays_siege",
        values=("France", "UE", "Hors-UE", "Inconnu"),
        ordinal=False,
        rationale="three exclusive classes, UE = EU outside France (A4); 'Inconnu' is set in "
        "silver after deducting France from the region, never from a raw value",
    ),
    "taille_fournisseur": CategoryMap(
        column="taille_fournisseur",
        values=("TPE", "PME", "ETI", "GE"),
        ordinal=True,
        rationale="ordinal by company size, smallest first (not alphabetical: ETI, GE, PME, TPE)",
    ),
    "certifie_iso": CategoryMap(
        column="certifie_iso",
        values=("Non", "Oui"),
        ordinal=False,
        aliases={"n": "Non", "0": "Non", "o": "Oui", "1": "Oui"},
        rationale="binary; '1' = Oui and '0' = Non is an assumption, consistent with proportions",
    ),
    "region_siege": CategoryMap(
        column="region_siege",
        values=(
            "Auvergne-Rhone-Alpes",
            "Bretagne",
            "Grand Est",
            "Hauts-de-France",
            "Ile-de-France",
            "Nouvelle-Aquitaine",
            "Occitanie",
            "Hors France",
        ),
        ordinal=False,
        rationale="nominal, alphabetical; empty outside France is structural, set to 'Hors France' "
        "in silver (A4)",
    ),
    "couleur_logo": CategoryMap(
        column="couleur_logo",
        values=("Bleu", "Gris", "Noir", "Orange", "Rouge", "Vert"),
        ordinal=False,
        rationale="nominal, alphabetical; suspected decoy kept to prove it by permutation",
    ),
}

COMMENT_THEMES = CategoryMap(
    column="commentaire_acheteur",
    values=("absent", "neutre", "financier", "retards", "positif"),
    ordinal=False,
    aliases={
        normalise(text): theme
        for theme, texts in {
            "neutre": ("Revue de panel nominale.", "RAS.", "Suivi standard."),
            "financier": (
                "Difficultes financieres signalees, vigilance renforcee.",
                "Situation financiere degradee, a surveiller.",
                "Sante financiere fragile, suivi rapproche.",
            ),
            "retards": (
                "Livraisons souvent en retard, a suivre.",
                "Retards de livraison recurrents ce trimestre.",
                "Delais non tenus a plusieurs reprises.",
            ),
            "positif": (
                "Fournisseur fiable, partenaire cle.",
                "Fournisseur fiable, audit tres satisfaisant.",
                "Partenaire cle, livraisons conformes.",
            ),
        }.items()
        for text in texts
    },
    rationale="12 template texts reduced to a theme; the text itself never goes beyond bronze; an "
    "empty comment becomes 'absent' in silver",
)

REFERENTIAL_CATALOGUES = {
    "criticite": CategoryMap(
        column="criticite",
        values=("Faible", "Moyenne", "Elevee"),
        ordinal=True,
        rationale="ordinal by impact of a rupture",
    ),
    "exigence_certif": CategoryMap(
        column="exigence_certif", values=("Non", "Oui"), ordinal=False, rationale="binary"
    ),
}

# Columns deliberately not encoded, with the reason, so that the decision is not taken again.
EXCLUDED = {
    "code_acheteur": "excluded from the model: data about an employee, out of purpose (A8)",
    "jour_referencement": "100 % redundant with date_referencement; cyclic, not ordinal (P2.06)",
    "fournisseur_id": "identifier, pseudonymised in silver, never a feature",
}


def catalogue_report(raw: pd.Series, catalogue: CategoryMap) -> pd.DataFrame:
    """Raw value -> count -> canonical label -> code, to review before and after normalisation."""
    counts = raw.value_counts(dropna=False)
    table = pd.DataFrame({"raw": counts.index, "rows": counts.to_numpy()})
    table["canonical"] = table["raw"].map(catalogue.canonical)
    table["code"] = table["raw"].map(catalogue.encode).astype("Int64")
    return table
