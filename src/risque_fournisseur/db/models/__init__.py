"""Import every model so that ``Base.metadata`` (and Alembic autogenerate) sees all tables."""

from risque_fournisseur.db.models.bronze import (
    SOURCES,
    BronzePurchaseCategory,
    BronzeSupplier,
    BronzeSupplierSample,
)
from risque_fournisseur.db.models.feedback import Audit, Decision, Event, Validation
from risque_fournisseur.db.models.gold import (
    GoldDataQuality,
    GoldSupplierFeatures,
    GoldSupplierOutcomes,
)
from risque_fournisseur.db.models.ops import DerivationRun, IngestionBatch, TransformationRun
from risque_fournisseur.db.models.scoring import PanelScore, Prediction
from risque_fournisseur.db.models.silver import (
    SilverPurchaseCategory,
    SilverQuarantine,
    SilverSupplier,
    SilverSupplierOutcome,
)

__all__ = [
    "Audit",
    "Decision",
    "Event",
    "Prediction",
    "Validation",
    "SOURCES",
    "BronzePurchaseCategory",
    "BronzeSupplier",
    "BronzeSupplierSample",
    "DerivationRun",
    "GoldDataQuality",
    "GoldSupplierFeatures",
    "GoldSupplierOutcomes",
    "IngestionBatch",
    "SilverPurchaseCategory",
    "SilverQuarantine",
    "SilverSupplier",
    "SilverSupplierOutcome",
    "PanelScore",
    "TransformationRun",
]
