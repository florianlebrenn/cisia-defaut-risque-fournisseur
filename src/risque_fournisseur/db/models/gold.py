"""Gold layer: the input contract of the model (plans/004_gold_dataset.md).

``gold_supplier_features`` holds every candidate input, known at the panel review, and nothing else;
``gold_supplier_outcomes`` holds the targets, the two leaks (for the leak demonstration only), the
confidence score and the train / test assignment. The model reads its inputs from the first table
only; ``features.FORBIDDEN_FEATURES`` must never appear in it (checked by a test, by the build and
when ``X`` is made). As in silver, every CHECK is named and declared at table level.
"""

from datetime import datetime
from decimal import Decimal
from uuid import UUID

from sqlalchemy import (
    CHAR,
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Double,
    ForeignKey,
    Identity,
    Integer,
    Numeric,
    SmallInteger,
    String,
    Text,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.sql.naming import conv

from risque_fournisseur.categories import COMMENT_THEMES
from risque_fournisseur.dates import WEEKDAYS_FR
from risque_fournisseur.db.base import Base
from risque_fournisseur.db.models.silver import SCORE_COLUMNS, _catalogue, _in, _score_range

SPLITS = ("train", "test")
CV_FOLDS = 5
CHECK_STATUSES = ("pass", "fail")


class GoldAuditMixin:
    feature_version: Mapped[str] = mapped_column(String(16), nullable=False)
    gold_processed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class GoldSupplierFeatures(GoldAuditMixin, Base):
    """One supplier, every candidate input known at the review (5 000 rows)."""

    __tablename__ = "gold_supplier_features"
    __table_args__ = (
        _catalogue("categorie_achat"),
        _catalogue("pays_siege"),
        _catalogue("taille_fournisseur"),
        _catalogue("couleur_logo"),
        _catalogue("region_siege"),
        _catalogue("criticite"),
        CheckConstraint(_in("commentaire_theme", COMMENT_THEMES.values), name="theme_catalogue"),
        CheckConstraint(_in("jour_referencement", WEEKDAYS_FR), name="jour_catalogue"),
        *(_score_range(column) for column in SCORE_COLUMNS),
        CheckConstraint("chiffre_affaires_keur > 0", name="chiffre_affaires_positive"),
        CheckConstraint("volume_annuel_keur >= 0", name="volume_non_negative"),
        CheckConstraint("ratio_volume_ca BETWEEN 0 AND 1", name="ratio_volume_ca_range"),
        CheckConstraint("panier_moyen_keur > 0", name="panier_moyen_positive"),
        CheckConstraint("nb_litiges_12m >= 0", name="nb_litiges_non_negative"),
        CheckConstraint("nb_commandes_12m >= 0", name="nb_commandes_non_negative"),
        CheckConstraint("delai_paiement_convenu_jours > 0", name="delai_paiement_positive"),
        CheckConstraint("anciennete_calculee_ans >= 0", name="anciennete_non_negative"),
        {"schema": "gold"},
    )

    fournisseur_key: Mapped[str] = mapped_column(
        CHAR(64), ForeignKey("silver.silver_supplier.fournisseur_key"), primary_key=True
    )
    sante_financiere_note: Mapped[Decimal | None] = mapped_column(Numeric(4, 1))
    dependance_ca_pct: Mapped[Decimal | None] = mapped_column(Numeric(4, 1))
    retards_livraison_passes_pct: Mapped[Decimal | None] = mapped_column(Numeric(4, 1))
    taux_defaut_qualite_pct: Mapped[Decimal | None] = mapped_column(Numeric(4, 1))
    note_audit_fournisseur: Mapped[Decimal | None] = mapped_column(Numeric(4, 1))
    capacite_production: Mapped[Decimal | None] = mapped_column(Numeric(4, 1))
    chiffre_affaires_keur: Mapped[Decimal] = mapped_column(Numeric(9, 1), nullable=False)
    volume_annuel_keur: Mapped[Decimal | None] = mapped_column(Numeric(9, 1))
    nb_litiges_12m: Mapped[int] = mapped_column(Integer, nullable=False)
    nb_commandes_12m: Mapped[int] = mapped_column(Integer, nullable=False)
    delai_paiement_convenu_jours: Mapped[int] = mapped_column(Integer, nullable=False)
    anciennete_calculee_ans: Mapped[Decimal] = mapped_column(Numeric(5, 2), nullable=False)
    categorie_achat: Mapped[str] = mapped_column(String(40), nullable=False)
    pays_siege: Mapped[str] = mapped_column(String(8), nullable=False)
    taille_fournisseur: Mapped[str] = mapped_column(String(3), nullable=False)
    certifie_iso: Mapped[bool] = mapped_column(Boolean, nullable=False)
    commentaire_theme: Mapped[str] = mapped_column(String(12), nullable=False)
    couleur_logo: Mapped[str] = mapped_column(String(8), nullable=False)
    region_siege: Mapped[str] = mapped_column(String(24), nullable=False)
    jour_referencement: Mapped[str] = mapped_column(String(8), nullable=False)
    ratio_volume_ca: Mapped[float | None] = mapped_column(Double)
    panier_moyen_keur: Mapped[float | None] = mapped_column(Double)
    certif_exigee_absente: Mapped[bool] = mapped_column(Boolean, nullable=False)
    criticite: Mapped[str] = mapped_column(String(8), nullable=False)


class GoldSupplierOutcomes(GoldAuditMixin, Base):
    """Targets, leaks (demonstration only), confidence and train / test split: never inputs."""

    __tablename__ = "gold_supplier_outcomes"
    __table_args__ = (
        CheckConstraint(
            "risque_defaut = (mise_en_defaut_effective > 0)", name="risk_iff_default_amount"
        ),
        CheckConstraint("NOT incident_rupture_constate OR risque_defaut", name="rupture_is_risk"),
        CheckConstraint("delai_livraison_moyen_jours > 0", name="delai_livraison_positive"),
        CheckConstraint("confidence_score BETWEEN 0 AND 100", name="confidence_score_range"),
        CheckConstraint(f"split IS NULL OR {_in('split', SPLITS)}", name="split_values"),
        CheckConstraint(f"cv_fold BETWEEN 1 AND {CV_FOLDS}", name="cv_fold_range"),
        # train <=> a fold; test or not yet split => no fold (plans/007). IS NOT DISTINCT FROM is
        # never NULL: with "split = 'train'", an unsplit row makes the CHECK NULL, i.e. accepted.
        CheckConstraint(
            "(split IS NOT DISTINCT FROM 'train') = (cv_fold IS NOT NULL)", name="cv_fold_iff_train"
        ),
        {"schema": "gold"},
    )

    fournisseur_key: Mapped[str] = mapped_column(
        CHAR(64),
        # explicit name: the convention gives 64 characters, and PostgreSQL truncates beyond 63
        ForeignKey(
            "gold.gold_supplier_features.fournisseur_key",
            name=conv("fk_gold_supplier_outcomes_fournisseur_key_features"),
        ),
        primary_key=True,
    )
    risque_defaut: Mapped[bool] = mapped_column(Boolean, nullable=False)
    delai_livraison_moyen_jours: Mapped[int] = mapped_column(Integer, nullable=False)
    mise_en_defaut_effective: Mapped[Decimal] = mapped_column(Numeric(6, 1), nullable=False)
    incident_rupture_constate: Mapped[bool] = mapped_column(Boolean, nullable=False)
    confidence_score: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    split: Mapped[str | None] = mapped_column(String(5))  # written once, at P4.02
    cv_fold: Mapped[int | None] = mapped_column(SmallInteger)  # written with split (plans/007)


class GoldDataQuality(Base):
    """One quality check per gold build: the validation gate, traced."""

    __tablename__ = "gold_data_quality"
    __table_args__ = (
        CheckConstraint(_in("status", CHECK_STATUSES), name="status"),
        {"schema": "gold"},
    )

    check_id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    run_id: Mapped[UUID] = mapped_column(Uuid, nullable=False, index=True)
    check_name: Mapped[str] = mapped_column(String(64), nullable=False)
    expected: Mapped[str] = mapped_column(Text, nullable=False)
    observed: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(4), nullable=False)
    checked_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
