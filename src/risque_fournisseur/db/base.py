"""ORM base: one naming convention for every constraint, and the lineage carried by bronze rows."""

from datetime import datetime
from uuid import UUID

from sqlalchemy import BigInteger, DateTime, ForeignKey, Identity, Integer, MetaData, Text, func
from sqlalchemy.orm import DeclarativeBase, Mapped, declared_attr, mapped_column

# Without it, PostgreSQL names constraints itself and Alembic proposes spurious drop/create pairs.
NAMING_CONVENTION = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

LAYER_SCHEMAS = ("ops", "bronze", "silver", "gold", "scoring", "feedback")


class Base(DeclarativeBase):
    """Declarative base shared by every ORM model (ops, bronze, then silver and gold)."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class LineageMixin:
    """Technical columns on every bronze row: which batch, file and line it comes from."""

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    source_file: Mapped[str] = mapped_column(Text, nullable=False)
    source_row_number: Mapped[int] = mapped_column(Integer, nullable=False)  # header = 1
    record_hash: Mapped[str] = mapped_column(Text, nullable=False)  # sha256 of the raw line
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    @declared_attr
    def batch_id(cls) -> Mapped[UUID]:  # noqa: N805 - SQLAlchemy declared_attr convention
        return mapped_column(ForeignKey("ops.ingestion_batch.batch_id"), nullable=False, index=True)
