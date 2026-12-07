"""Silver layer: cleaned, typed, deduplicated and pseudonymised (plans/003_silver_dataset.md).

Two supplier tables share one grain and one key: ``silver_supplier`` holds what is known at the
panel review, ``silver_supplier_outcome`` what is observed afterwards or serves as a target, so that
features can only be built from the first one. Every CHECK constraint is named and declared at table
level: Alembic does not compare CHECK constraints, so a test reads them back from the database.
Domains are business domains (0-100 for a score), not the observed ranges.
"""

from datetime import date, datetime
from decimal import Decimal
from uuid import UUID

from sqlalchemy import (
    CHAR,
    BigInteger,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Identity,
    Integer,
    Numeric,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from risque_fournisseur.categories import (
    COMMENT_THEMES,
    REFERENTIAL_CATALOGUES,
    SUPPLIER_CATALOGUES,
)
from risque_fournisseur.db.base import Base

SCORE_COLUMNS = (
    "sante_financiere_note",
    "dependance_ca_pct",
    "retards_livraison_passes_pct",
    "taux_defaut_qualite_pct",
    "note_audit_fournisseur",
    "capacite_production",
)
QUARANTINE_REASONS = ("duplicate_exact",)
DISPOSITIONS = ("merged", "flagged", "rejected")


def _in(column: str, values: tuple[str, ...]) -> str:
    """SQL ``column IN ('a', 'b')``; also correct for a single value, unlike a Python tuple."""
    quoted = ", ".join("'" + value.replace("'", "''") + "'" for value in values)
    return f"{column} IN ({quoted})"


def _catalogue(column: str) -> CheckConstraint:
    labels = (SUPPLIER_CATALOGUES | REFERENTIAL_CATALOGUES)[column].values
    return CheckConstraint(_in(column, labels), name=f"{column}_catalogue")


def _score_range(column: str) -> CheckConstraint:
    return CheckConstraint(f"{column} BETWEEN 0 AND 100", name=f"{column}_range")


class SilverAuditMixin:
    """Which rule version wrote the row, and when; one application timestamp per run."""

    transformation_version: Mapped[str] = mapped_column(String(16), nullable=False)
    silver_processed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class SilverPurchaseCategory(SilverAuditMixin, Base):
    """One purchase category of the referential (9 rows)."""

    __tablename__ = "silver_purchase_category"
    __table_args__ = (
        _catalogue("categorie_achat"),
        _catalogue("criticite"),
        CheckConstraint("delai_ref_jours > 0", name="delai_ref_jours_positive"),
        _score_range("taux_defaut_ref_pct"),
        {"schema": "silver"},
    )

    categorie_achat: Mapped[str] = mapped_column(String(40), primary_key=True)
    criticite: Mapped[str] = mapped_column(String(8), nullable=False)
    delai_ref_jours: Mapped[int] = mapped_column(Integer, nullable=False)
    taux_defaut_ref_pct: Mapped[Decimal] = mapped_column(Numeric(4, 1), nullable=False)
    exigence_certif: Mapped[bool] = mapped_column(Boolean, nullable=False)
    bronze_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("bronze.bronze_purchase_category.id"), nullable=False, unique=True
    )


class SilverSupplier(SilverAuditMixin, Base):
    """One supplier, as known at the panel review (5 000 rows); NULL means absent in the source."""

    __tablename__ = "silver_supplier"
    __table_args__ = (
        CheckConstraint("fournisseur_key ~ '^[0-9a-f]{64}$'", name="fournisseur_key_hex"),
        CheckConstraint("anciennete_calculee_ans >= 0", name="anciennete_non_negative"),
        _catalogue("categorie_achat"),
        _catalogue("pays_siege"),
        _catalogue("taille_fournisseur"),
        _catalogue("couleur_logo"),
        _catalogue("region_siege"),
        CheckConstraint(_in("commentaire_theme", COMMENT_THEMES.values), name="theme_catalogue"),
        *(_score_range(column) for column in SCORE_COLUMNS),
        CheckConstraint("chiffre_affaires_keur > 0", name="chiffre_affaires_positive"),
        CheckConstraint("volume_annuel_keur >= 0", name="volume_non_negative"),
        # Rule of the statement ("volume <= CA"), 0 violation measured; NULL volume passes.
        CheckConstraint(
            "volume_annuel_keur <= chiffre_affaires_keur", name="volume_within_turnover"
        ),
        CheckConstraint("nb_litiges_12m >= 0", name="nb_litiges_non_negative"),
        CheckConstraint("nb_commandes_12m >= 0", name="nb_commandes_non_negative"),
        CheckConstraint("delai_paiement_convenu_jours > 0", name="delai_paiement_positive"),
        CheckConstraint("confidence_score BETWEEN 0 AND 100", name="confidence_score_range"),
        {"schema": "silver"},
    )

    fournisseur_key: Mapped[str] = mapped_column(CHAR(64), primary_key=True)  # HMAC-SHA256
    bronze_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("bronze.bronze_supplier.id"), nullable=False, unique=True
    )
    date_referencement: Mapped[date] = mapped_column(Date, nullable=False)
    anciennete_calculee_ans: Mapped[Decimal] = mapped_column(Numeric(5, 2), nullable=False)
    categorie_achat: Mapped[str] = mapped_column(
        String(40), ForeignKey("silver.silver_purchase_category.categorie_achat"), nullable=False
    )
    pays_siege: Mapped[str] = mapped_column(String(8), nullable=False)
    taille_fournisseur: Mapped[str] = mapped_column(String(3), nullable=False)
    certifie_iso: Mapped[bool] = mapped_column(Boolean, nullable=False)
    sante_financiere_note: Mapped[Decimal | None] = mapped_column(Numeric(4, 1))
    chiffre_affaires_keur: Mapped[Decimal] = mapped_column(Numeric(9, 1), nullable=False)
    dependance_ca_pct: Mapped[Decimal | None] = mapped_column(Numeric(4, 1))
    retards_livraison_passes_pct: Mapped[Decimal | None] = mapped_column(Numeric(4, 1))
    taux_defaut_qualite_pct: Mapped[Decimal | None] = mapped_column(Numeric(4, 1))
    nb_litiges_12m: Mapped[int] = mapped_column(Integer, nullable=False)
    note_audit_fournisseur: Mapped[Decimal | None] = mapped_column(Numeric(4, 1))
    capacite_production: Mapped[Decimal | None] = mapped_column(Numeric(4, 1))
    nb_commandes_12m: Mapped[int] = mapped_column(Integer, nullable=False)
    volume_annuel_keur: Mapped[Decimal | None] = mapped_column(Numeric(9, 1))
    delai_paiement_convenu_jours: Mapped[int] = mapped_column(Integer, nullable=False)
    couleur_logo: Mapped[str] = mapped_column(String(8), nullable=False)
    region_siege: Mapped[str] = mapped_column(String(24), nullable=False)
    commentaire_theme: Mapped[str] = mapped_column(String(12), nullable=False)
    confidence_score: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    confidence_comment: Mapped[str | None] = mapped_column(Text)


class SilverSupplierOutcome(SilverAuditMixin, Base):
    """What is observed after the review, or serves as a target; never a model input."""

    __tablename__ = "silver_supplier_outcome"
    __table_args__ = (
        CheckConstraint("mise_en_defaut_effective >= 0", name="mise_en_defaut_non_negative"),
        CheckConstraint("delai_livraison_moyen_jours > 0", name="delai_livraison_positive"),
        # A1: the target is 1 exactly when a default amount is observed (5 000 / 5 000 checked).
        CheckConstraint(
            "risque_defaut = (mise_en_defaut_effective > 0)", name="risk_iff_default_amount"
        ),
        # A rupture is a default (0 exception measured).
        CheckConstraint("NOT incident_rupture_constate OR risque_defaut", name="rupture_is_risk"),
        {"schema": "silver"},
    )

    fournisseur_key: Mapped[str] = mapped_column(
        CHAR(64), ForeignKey("silver.silver_supplier.fournisseur_key"), primary_key=True
    )
    risque_defaut: Mapped[bool] = mapped_column(Boolean, nullable=False)
    mise_en_defaut_effective: Mapped[Decimal] = mapped_column(Numeric(6, 1), nullable=False)
    incident_rupture_constate: Mapped[bool] = mapped_column(Boolean, nullable=False)
    delai_livraison_moyen_jours: Mapped[int] = mapped_column(Integer, nullable=False)


class SilverQuarantine(Base):
    """Audit of set-aside bronze rows, one row per (bronze row, reason); not a bin.

    ``payload`` holds the set-aside row without the columns excluded from silver (clear
    identifier, buyer code, free comment), so that they never come back through the audit.
    """

    __tablename__ = "silver_quarantine"
    __table_args__ = (
        CheckConstraint(_in("source_table", ("bronze_supplier",)), name="source_table"),
        CheckConstraint(_in("reason_code", QUARANTINE_REASONS), name="reason_code"),
        CheckConstraint(_in("disposition", DISPOSITIONS), name="disposition"),
        UniqueConstraint("source_table", "source_record_id", "reason_code"),
        {"schema": "silver"},
    )

    quarantine_id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    source_table: Mapped[str] = mapped_column(String(32), nullable=False)
    source_record_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    source_batch_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("ops.ingestion_batch.batch_id"), nullable=False
    )
    source_row_number: Mapped[int] = mapped_column(Integer, nullable=False)
    source_record_hash: Mapped[str] = mapped_column(Text, nullable=False)
    business_key: Mapped[str] = mapped_column(CHAR(64), nullable=False, index=True)
    kept_bronze_id: Mapped[int | None] = mapped_column(BigInteger)
    reason_code: Mapped[str] = mapped_column(String(32), nullable=False)
    disposition: Mapped[str] = mapped_column(String(16), nullable=False)
    reason_detail: Mapped[str | None] = mapped_column(Text)
    rule_name: Mapped[str] = mapped_column(String(64), nullable=False)
    rule_version: Mapped[str] = mapped_column(String(16), nullable=False)
    payload: Mapped[dict] = mapped_column(JSONB, nullable=False)
