"""Schema ``scoring``: what each panel review proposed for each supplier (plans/023).

One row per supplier and review date: the natural key is the primary key, so a replayed flow updates
the row instead of adding one, and the database itself refuses a duplicate should the code regress.
Each row carries the hash of the model that produced it.
"""

from datetime import date, datetime

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    Identity,
    Index,
    Integer,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from risque_fournisseur.db.base import Base

MEASURES = ("audit", "surveillance", "aucune")
CRITICALITIES = ("Faible", "Moyenne", "Elevee")


class PanelScore(Base):
    """The score of one supplier at one panel review, and the measure proposed to the buyer."""

    __tablename__ = "panel_score"
    __table_args__ = (
        CheckConstraint(f"measure IN {MEASURES}", name="measure"),
        CheckConstraint(f"criticite IN {CRITICALITIES}", name="criticite"),
        CheckConstraint("probability BETWEEN 0 AND 1", name="probability"),
        CheckConstraint("rank >= 1", name="rank"),
        {"schema": "scoring"},
    )

    fournisseur_key: Mapped[str] = mapped_column(Text, primary_key=True)
    review_date: Mapped[date] = mapped_column(Date, primary_key=True)
    probability: Mapped[float] = mapped_column(Float, nullable=False)
    criticite: Mapped[str] = mapped_column(Text, nullable=False)
    expected_loss_eur: Mapped[float] = mapped_column(Float, nullable=False)
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    measure: Mapped[str] = mapped_column(Text, nullable=False)
    model_sha256: Mapped[str] = mapped_column(Text, nullable=False)
    scored_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class Prediction(Base):
    """One supplier in one execution of the panel scoring: append-only (plan 030).

    A replayed or rolled-back scoring adds an execution (``run_id``); it never overwrites the
    prediction a buyer acted on. A database trigger refuses UPDATE, DELETE and TRUNCATE (migration
    0008), so the guarantee does not rest on the code alone.
    """

    __tablename__ = "prediction"
    __table_args__ = (
        CheckConstraint(f"measure IN {MEASURES}", name="measure"),
        CheckConstraint(f"criticite IN {CRITICALITIES}", name="criticite"),
        CheckConstraint("probability BETWEEN 0 AND 1", name="probability"),
        CheckConstraint("rank >= 1", name="rank"),
        UniqueConstraint("run_id", "fournisseur_key", name="uq_prediction_run_id_fournisseur_key"),
        Index("ix_prediction_supplier_review", "fournisseur_key", "review_date"),
        {"schema": "scoring"},
    )

    prediction_id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    run_id: Mapped[str] = mapped_column(Text, nullable=False)
    fournisseur_key: Mapped[str] = mapped_column(Text, nullable=False)
    review_date: Mapped[date] = mapped_column(Date, nullable=False)
    gold_version: Mapped[str] = mapped_column(Text, nullable=False)
    probability: Mapped[float] = mapped_column(Float, nullable=False)
    criticite: Mapped[str] = mapped_column(Text, nullable=False)
    expected_loss_eur: Mapped[float] = mapped_column(Float, nullable=False)
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    measure: Mapped[str] = mapped_column(Text, nullable=False)
    audit_cutoff_eur: Mapped[float] = mapped_column(Float, nullable=False)
    monitoring_cutoff_eur: Mapped[float | None] = mapped_column(Float, nullable=True)
    expected_delay_days: Mapped[float] = mapped_column(Float, nullable=False)
    risk_model_sha256: Mapped[str] = mapped_column(Text, nullable=False)
    delay_model_sha256: Mapped[str] = mapped_column(Text, nullable=False)
    scored_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
