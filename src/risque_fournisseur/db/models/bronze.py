"""Bronze layer: faithful copies of the source CSV files.

Every source column is ``Text`` and keeps its source (French) name; an empty cell stays ``''``,
never NULL. No business constraint: duplicates must be able to enter so that they can be traced.
"""

from datetime import date, datetime
from decimal import Decimal

from sqlalchemy import CheckConstraint, Date, DateTime, Numeric, SmallInteger, Text
from sqlalchemy.orm import Mapped, mapped_column

from risque_fournisseur.db.base import Base, LineageMixin

SUPPLIER_COLUMNS = (
    "fournisseur_id",
    "date_referencement",
    "jour_referencement",
    "categorie_achat",
    "pays_siege",
    "taille_fournisseur",
    "certifie_iso",
    "sante_financiere_note",
    "chiffre_affaires_keur",
    "dependance_ca_pct",
    "anciennete_relation_ans",
    "retards_livraison_passes_pct",
    "taux_defaut_qualite_pct",
    "nb_litiges_12m",
    "note_audit_fournisseur",
    "capacite_production",
    "nb_commandes_12m",
    "volume_annuel_keur",
    "delai_paiement_convenu_jours",
    "couleur_logo",
    "code_acheteur",
    "region_siege",
    "commentaire_acheteur",
    "mise_en_defaut_effective",
    "incident_rupture_constate",
    "delai_livraison_moyen_jours",
    "risque_defaut",
)

PURCHASE_CATEGORY_COLUMNS = (
    "categorie_achat",
    "criticite",
    "delai_ref_jours",
    "taux_defaut_ref_pct",
    "exigence_certif",
)


def _text_columns(names: tuple[str, ...]) -> dict:
    """One non-null Text column per source header: '' is kept as a value, not turned into NULL."""
    return {name: mapped_column(Text, nullable=False) for name in names}


class SupplierDerivedMixin:
    """Derived columns, filled by a separate, replayable pass (``derive.py``), never at ingestion.

    They sit beside the raw columns, which stay untouched. NULL means "not derivable" and is
    counted by the pass. Business rules (deducing France from the region, 'Hors France',
    'absent') are applied in silver, not here.
    """

    date_referencement_on: Mapped[date | None] = mapped_column(Date)
    anciennete_calculee_ans: Mapped[Decimal | None] = mapped_column(Numeric(5, 2))
    categorie_achat_code: Mapped[int | None] = mapped_column(SmallInteger)
    pays_siege_code: Mapped[int | None] = mapped_column(SmallInteger)
    taille_fournisseur_code: Mapped[int | None] = mapped_column(SmallInteger)
    certifie_iso_code: Mapped[int | None] = mapped_column(SmallInteger)
    region_siege_code: Mapped[int | None] = mapped_column(SmallInteger)
    couleur_logo_code: Mapped[int | None] = mapped_column(SmallInteger)
    commentaire_theme_code: Mapped[int | None] = mapped_column(SmallInteger)


class ConfidenceMixin:
    """Row confidence, filled by ``quality.py`` (plans/002); never overwrites a source column.

    The status (valid / warning / invalid) is derived from the score, never stored.
    """

    confidence_score: Mapped[int] = mapped_column(
        SmallInteger,
        CheckConstraint("confidence_score BETWEEN 0 AND 100", name="confidence_score_range"),
        nullable=False,
        server_default="100",
    )
    confidence_comment: Mapped[str | None] = mapped_column(Text)
    confidence_rules_version: Mapped[str | None] = mapped_column(Text)
    confidence_scored_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class PurchaseCategoryDerivedMixin:
    """Derived codes of the referential, filled by ``derive.py``."""

    criticite_code: Mapped[int | None] = mapped_column(SmallInteger)
    exigence_certif_code: Mapped[int | None] = mapped_column(SmallInteger)


def _bronze_table(
    class_name: str, table_name: str, columns: tuple[str, ...], *mixins: type
) -> type:
    attributes = {
        "__tablename__": table_name,
        "__table_args__": {"schema": "bronze"},
        "__source_columns__": columns,
    }
    return type(class_name, (*mixins, LineageMixin, Base), attributes | _text_columns(columns))


BronzeSupplier = _bronze_table(
    "BronzeSupplier", "bronze_supplier", SUPPLIER_COLUMNS, SupplierDerivedMixin, ConfidenceMixin
)
BronzeSupplierSample = _bronze_table(
    "BronzeSupplierSample",
    "bronze_supplier_sample",
    SUPPLIER_COLUMNS,
    SupplierDerivedMixin,
    ConfidenceMixin,
)
BronzePurchaseCategory = _bronze_table(
    "BronzePurchaseCategory",
    "bronze_purchase_category",
    PURCHASE_CATEGORY_COLUMNS,
    PurchaseCategoryDerivedMixin,
)

# Source file -> bronze model, used by the ingestion (P2.05) and by the header tests.
SOURCES = {
    "risque_fournisseur_complet.csv": BronzeSupplier,
    "risque_fournisseur_echantillon.csv": BronzeSupplierSample,
    "referentiel_categorie_achat.csv": BronzePurchaseCategory,
}
