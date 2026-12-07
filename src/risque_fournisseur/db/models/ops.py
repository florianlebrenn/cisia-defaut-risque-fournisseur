"""Technical schema ``ops``: ingestion batches and derivation runs (tables are not prefixed)."""

from datetime import datetime
from uuid import UUID

from sqlalchemy import CheckConstraint, DateTime, Index, Integer, Text, Uuid, func
from sqlalchemy.orm import Mapped, mapped_column

from risque_fournisseur.db.base import Base

RUN_STATUSES = ("running", "succeeded", "failed")
BATCH_STATUSES = RUN_STATUSES


class IngestionBatch(Base):
    """An ingestion run of one source file: fingerprint, counts and outcome."""

    __tablename__ = "ingestion_batch"
    __table_args__ = (
        CheckConstraint(f"status IN {BATCH_STATUSES}", name="status"),
        {"schema": "ops"},
    )

    batch_id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    source_file: Mapped[str] = mapped_column(Text, nullable=False)
    source_sha256: Mapped[str] = mapped_column(Text, nullable=False)
    target_table: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    rows_read: Mapped[int | None] = mapped_column(Integer)
    rows_written: Mapped[int | None] = mapped_column(Integer)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class DerivationRun(Base):
    """One run of a derivation rule on one bronze column: which rule version produced its values."""

    __tablename__ = "derivation_run"
    __table_args__ = (
        CheckConstraint(f"status IN {RUN_STATUSES}", name="status"),
        Index("ix_derivation_run_target", "target_table", "target_column", "started_at"),
        {"schema": "ops"},
    )

    run_id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    target_table: Mapped[str] = mapped_column(Text, nullable=False)
    target_column: Mapped[str] = mapped_column(Text, nullable=False)
    source_columns: Mapped[str] = mapped_column(Text, nullable=False)
    rule_version: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    rows_scanned: Mapped[int | None] = mapped_column(Integer)
    rows_filled: Mapped[int | None] = mapped_column(Integer)
    rows_null: Mapped[int | None] = mapped_column(Integer)
    error_message: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class TransformationRun(Base):
    """One write of one silver table; the runs of one build share ``pipeline_run_id``."""

    __tablename__ = "transformation_run"
    __table_args__ = (
        CheckConstraint(f"status IN {RUN_STATUSES}", name="status"),
        Index("ix_transformation_run_target", "target_table", "started_at"),
        {"schema": "ops"},
    )

    run_id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    pipeline_run_id: Mapped[UUID] = mapped_column(Uuid, nullable=False)
    target_table: Mapped[str] = mapped_column(Text, nullable=False)
    source_batch_ids: Mapped[str] = mapped_column(Text, nullable=False)
    transformation_version: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    rows_read: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    rows_written: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    rows_unchanged: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    rows_quarantined: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    error_message: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
