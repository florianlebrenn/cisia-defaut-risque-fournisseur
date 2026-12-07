"""Schema ``feedback``: what was done after a panel review (plan 030, verite_terrain.md).

Every table is append-only (a database trigger refuses UPDATE, DELETE and TRUNCATE, migration 0009):
a correction is a new row that points to the one it replaces (``supersedes_id``). A buyer's decision
and an audit refer to the exact prediction they acted on (``run_id``, ``fournisseur_key``); an
event (failure, rupture) refers to the supplier only, since it may come without any alert.
"""

from datetime import date, datetime

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Identity,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from risque_fournisseur.db.base import Base
from risque_fournisseur.db.models.scoring import MEASURES

REASONS = ("connaissance_terrain", "capacite", "relation_strategique", "donnees_erronees", "autre")
CONCLUSIONS = ("risque_confirme", "risque_non_confirme", "indetermine")
ACTION_PLANS = (
    "double_sourcing",
    "stock_securite",
    "garantie_contractuelle",
    "paiement_accelere",
    "aucun",
)
EVENT_TYPES = ("defaillance", "rupture")
SOURCES = ("erp", "declaration", "publication")
KINDS = ("decision", "audit", "event")
PREDICTION = ["scoring.prediction.run_id", "scoring.prediction.fournisseur_key"]


class Decision(Base):
    """The measure a buyer retained for a supplier of the review, and why."""

    __tablename__ = "decision"
    __table_args__ = (
        CheckConstraint(f"measure_retained IN {MEASURES}", name="measure_retained"),
        CheckConstraint(f"reason_code IS NULL OR reason_code IN {REASONS}", name="reason_code"),
        CheckConstraint("char_length(reason_text) <= 300", name="reason_text"),
        CheckConstraint(
            "measure_retained = measure_proposed OR reason_code IS NOT NULL", name="reason_needed"
        ),
        ForeignKeyConstraint(["run_id", "fournisseur_key"], PREDICTION),
        {"schema": "feedback"},
    )

    decision_id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    request_key: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    run_id: Mapped[str] = mapped_column(Text, nullable=False)
    fournisseur_key: Mapped[str] = mapped_column(Text, nullable=False)
    measure_proposed: Mapped[str] = mapped_column(Text, nullable=False)
    measure_retained: Mapped[str] = mapped_column(Text, nullable=False)
    reason_code: Mapped[str | None] = mapped_column(Text, nullable=True)
    reason_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    supersedes_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("feedback.decision.decision_id"), nullable=True
    )
    entered_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class Audit(Base):
    """An audit carried out on a supplier of the review: date, note, conclusion, action plan."""

    __tablename__ = "audit"
    __table_args__ = (
        CheckConstraint("score_audit IS NULL OR score_audit BETWEEN 0 AND 100", name="score"),
        CheckConstraint(f"conclusion IN {CONCLUSIONS}", name="conclusion"),
        CheckConstraint(f"action_plan IN {ACTION_PLANS}", name="action_plan"),
        ForeignKeyConstraint(["run_id", "fournisseur_key"], PREDICTION),
        {"schema": "feedback"},
    )

    audit_id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    request_key: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    run_id: Mapped[str] = mapped_column(Text, nullable=False)
    fournisseur_key: Mapped[str] = mapped_column(Text, nullable=False)
    audit_date: Mapped[date] = mapped_column(Date, nullable=False)
    score_audit: Mapped[float | None] = mapped_column(Float, nullable=True)
    conclusion: Mapped[str] = mapped_column(Text, nullable=False)
    action_plan: Mapped[str] = mapped_column(Text, nullable=False)
    supersedes_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("feedback.audit.audit_id"), nullable=True
    )
    entered_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class Event(Base):
    """A failure or a rupture declared outside the ERP; tied to the supplier, not to an alert."""

    __tablename__ = "event"
    __table_args__ = (
        CheckConstraint(f"event_type IN {EVENT_TYPES}", name="event_type"),
        CheckConstraint(f"source IN {SOURCES}", name="source"),
        CheckConstraint("severity_eur IS NULL OR severity_eur >= 0", name="severity"),
        {"schema": "feedback"},
    )

    event_id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    request_key: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    fournisseur_key: Mapped[str] = mapped_column(Text, nullable=False)
    event_type: Mapped[str] = mapped_column(Text, nullable=False)
    event_date: Mapped[date] = mapped_column(Date, nullable=False)
    severity_eur: Mapped[float | None] = mapped_column(Float, nullable=True)
    source: Mapped[str] = mapped_column(Text, nullable=False)
    supersedes_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("feedback.event.event_id"), nullable=True
    )
    entered_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class Validation(Base):
    """A recorded entry checked by the reviewer: « enregistré » becomes « validé », once."""

    __tablename__ = "validation"
    __table_args__ = (
        CheckConstraint(f"kind IN {KINDS}", name="kind"),
        UniqueConstraint("kind", "target_id", name="uq_validation_kind_target_id"),
        {"schema": "feedback"},
    )

    validation_id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    kind: Mapped[str] = mapped_column(Text, nullable=False)
    target_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    validated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
