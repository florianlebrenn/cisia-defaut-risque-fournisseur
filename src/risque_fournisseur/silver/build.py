"""Build the silver layer from the latest bronze batches (plans/003_silver_dataset.md).

Steps: read the latest successful batch of each bronze table, set exact copies aside, transform
every row with pure functions, check every domain rule in Python, then write table by table with an
idempotent upsert, each write logged in ``ops.transformation_run``. A domain violation stops the
build before anything is written and lists every faulty row (D7); an unreadable value in an
optional column becomes NULL with the reason ``invalid_format`` and does not stop it. Rows of an
older batch that are absent from the latest one are not deleted: rebuild from scratch in that case.
"""

from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
from uuid import UUID

from pydantic import SecretStr
from sqlalchemy import Connection, Engine, select

from risque_fournisseur.categories import (
    COMMENT_THEMES,
    REFERENTIAL_CATALOGUES,
    SUPPLIER_CATALOGUES,
)
from risque_fournisseur.config import get_settings
from risque_fournisseur.db import get_engine
from risque_fournisseur.db.models import (
    BronzePurchaseCategory,
    BronzeSupplier,
    SilverPurchaseCategory,
    SilverQuarantine,
    SilverSupplier,
    SilverSupplierOutcome,
)
from risque_fournisseur.db.models.silver import SCORE_COLUMNS
from risque_fournisseur.db.write import log_failed, write_tables
from risque_fournisseur.ingestion import latest_batch_id
from risque_fournisseur.quality import row_reasons, score
from risque_fournisseur.silver.parsing import (
    InvalidFormat,
    parse_decimal,
    parse_flag,
    parse_integer,
)
from risque_fournisseur.silver.pseudonymise import check_secret, supplier_key

TRANSFORMATION_VERSION = "silver v1"
# Never copied to silver, nor to the quarantine payload (report P2.11): one list for both.
EXCLUDED_FROM_SILVER = (
    "fournisseur_id",
    "code_acheteur",
    "commentaire_acheteur",
    "jour_referencement",
    "anciennete_relation_ans",
)
OPTIONAL_DECIMALS = (*SCORE_COLUMNS, "volume_annuel_keur")


class DomainViolations(ValueError):
    """Rows that contradict a business rule: the build stops and lists all of them (D7)."""

    def __init__(self, violations: list[str]):
        super().__init__(f"{len(violations)} domain violation(s):\n" + "\n".join(violations))
        self.violations = violations


# --- Pure transformations ------------------------------------------------------------------------


def _optional_decimal(column: str, raw: str, reasons: list[str]) -> Decimal | None:
    try:
        return parse_decimal(column, raw)
    except InvalidFormat:
        reasons.append(f"invalid_format:{column}")
        return None


def _required(parse: Callable, column: str, raw: str, problems: list[str]):
    """A required value must be read: unreadable or empty is a violation, never a NULL."""
    try:
        value = parse(column, raw)
    except InvalidFormat:
        value = None
    if value is None:
        problems.append(f"{column}={raw!r}: required value unreadable or empty")
    return value


def _label(catalogue, raw: str, problems: list[str]) -> str | None:
    label = catalogue.canonical(raw)
    if label is None:
        problems.append(f"{catalogue.column}={raw!r}: outside catalogue {catalogue.version}")
    return label


def transform_supplier(row: dict, secret: SecretStr | None) -> tuple[dict, dict, list[str]]:
    """One bronze supplier row -> (silver_supplier row, outcome row, violations).

    Without a secret (exploration from the CSV files, see ``silver.frame``) the key is left empty.

    ``row`` holds the raw source columns plus the derived bronze columns ``date_referencement_on``
    and ``anciennete_calculee_ans``.
    """
    problems: list[str] = []
    reasons: list[str] = []
    catalogues = SUPPLIER_CATALOGUES
    country = row["pays_siege"].strip()
    region = row["region_siege"].strip()
    if country:
        pays = _label(catalogues["pays_siege"], country, problems)
    else:  # A4: France deduced from the region; otherwise unknown, never imputed
        pays = "France" if region else "Inconnu"
    comment = row["commentaire_acheteur"].strip()

    supplier = {
        "fournisseur_key": supplier_key(row["fournisseur_id"], secret) if secret else None,
        "date_referencement": row["date_referencement_on"],
        "anciennete_calculee_ans": row["anciennete_calculee_ans"],
        "categorie_achat": _label(catalogues["categorie_achat"], row["categorie_achat"], problems),
        "pays_siege": pays,
        "taille_fournisseur": _label(
            catalogues["taille_fournisseur"], row["taille_fournisseur"], problems
        ),
        "certifie_iso": _label(catalogues["certifie_iso"], row["certifie_iso"], problems) == "Oui",
        "chiffre_affaires_keur": _required(
            parse_decimal, "chiffre_affaires_keur", row["chiffre_affaires_keur"], problems
        ),
        "couleur_logo": _label(catalogues["couleur_logo"], row["couleur_logo"], problems),
        "region_siege": (
            _label(catalogues["region_siege"], region, problems) if region else "Hors France"
        ),
        "commentaire_theme": _label(COMMENT_THEMES, comment, problems) if comment else "absent",
    }
    for column in OPTIONAL_DECIMALS:
        supplier[column] = _optional_decimal(column, row[column], reasons)
    for column in ("nb_litiges_12m", "nb_commandes_12m", "delai_paiement_convenu_jours"):
        supplier[column] = _required(parse_integer, column, row[column], problems)
    for column in ("date_referencement", "anciennete_calculee_ans"):
        if supplier[column] is None:
            problems.append(f"{column}: derived value missing in bronze")

    # D1: the duplicate is resolved by the quarantine, so its penalty is not carried over.
    reasons = list(dict.fromkeys(row_reasons(row, duplicated_ids=set()) + reasons))
    supplier["confidence_score"] = score(reasons)
    supplier["confidence_comment"] = "; ".join(reasons) or None

    outcome = {
        "fournisseur_key": supplier["fournisseur_key"],
        "risque_defaut": _required(parse_flag, "risque_defaut", row["risque_defaut"], problems),
        "mise_en_defaut_effective": _required(
            parse_decimal, "mise_en_defaut_effective", row["mise_en_defaut_effective"], problems
        ),
        "incident_rupture_constate": _required(
            parse_flag, "incident_rupture_constate", row["incident_rupture_constate"], problems
        ),
        "delai_livraison_moyen_jours": _required(
            parse_integer,
            "delai_livraison_moyen_jours",
            row["delai_livraison_moyen_jours"],
            problems,
        ),
    }
    return supplier, outcome, problems + domain_problems(supplier, outcome)


def domain_problems(supplier: dict, outcome: dict) -> list[str]:
    """The CHECK constraints of models/silver.py, checked in Python to list every violation."""
    problems = [
        f"{c}={supplier[c]}: outside 0-100"
        for c in SCORE_COLUMNS
        if supplier[c] is not None and not 0 <= supplier[c] <= 100
    ]
    ca, volume = supplier["chiffre_affaires_keur"], supplier["volume_annuel_keur"]
    if ca is not None and ca <= 0:
        problems.append(f"chiffre_affaires_keur={ca}: not positive")
    if volume is not None and ca is not None and volume > ca:
        problems.append(f"volume_annuel_keur={volume} > chiffre_affaires_keur={ca}")
    if supplier["delai_paiement_convenu_jours"] == 0:
        problems.append("delai_paiement_convenu_jours=0: not positive")
    if outcome["delai_livraison_moyen_jours"] == 0:
        problems.append("delai_livraison_moyen_jours=0: not positive")
    risk, amount = outcome["risque_defaut"], outcome["mise_en_defaut_effective"]
    if risk is not None and amount is not None and risk != (amount > 0):
        problems.append(f"A1: risque_defaut={risk} but mise_en_defaut_effective={amount}")
    if outcome["incident_rupture_constate"] and risk is False:
        problems.append("incident_rupture_constate without risque_defaut")
    return problems


def transform_category(row: dict) -> tuple[dict, list[str]]:
    problems: list[str] = []
    category = {
        "categorie_achat": _label(
            SUPPLIER_CATALOGUES["categorie_achat"], row["categorie_achat"], problems
        ),
        "criticite": _label(REFERENTIAL_CATALOGUES["criticite"], row["criticite"], problems),
        "delai_ref_jours": _required(
            parse_integer, "delai_ref_jours", row["delai_ref_jours"], problems
        ),
        "taux_defaut_ref_pct": _required(
            parse_decimal, "taux_defaut_ref_pct", row["taux_defaut_ref_pct"], problems
        ),
        "exigence_certif": _label(
            REFERENTIAL_CATALOGUES["exigence_certif"], row["exigence_certif"], problems
        )
        == "Oui",
    }
    return category, problems


def quarantine_payload(row: dict) -> dict:
    """The set-aside raw row, without any column excluded from silver."""
    return {k: v for k, v in row.items() if k not in EXCLUDED_FROM_SILVER}


# --- Database ------------------------------------------------------------------------------------


def _latest_rows(connection: Connection, model: type, batch_id: UUID) -> list[dict]:
    table = model.__table__
    query = select(table).where(table.c.batch_id == batch_id).order_by(table.c.source_row_number)
    return [dict(r._mapping) for r in connection.execute(query)]


def build_silver(engine: Engine | None = None, secret: SecretStr | None = None) -> dict[str, dict]:
    """Build the four silver tables; return the counts written per table."""
    engine = engine or get_engine()
    secret = secret if secret is not None else get_settings().pseudonymisation_key
    check_secret(secret)  # D6: stop before reading anything
    supplier_batch = latest_batch_id("bronze.bronze_supplier", engine)
    category_batch = latest_batch_id("bronze.bronze_purchase_category", engine)
    if supplier_batch is None or category_batch is None:
        raise RuntimeError("No successful bronze batch: run make db-ingest first")

    with engine.connect() as connection:
        bronze_categories = _latest_rows(connection, BronzePurchaseCategory, category_batch)
        bronze_suppliers = _latest_rows(connection, BronzeSupplier, supplier_batch)

    processed_at = datetime.now(UTC)  # one application timestamp for the whole run
    audit = {"transformation_version": TRANSFORMATION_VERSION, "silver_processed_at": processed_at}
    violations: list[str] = []

    categories = []
    for row in bronze_categories:
        category, problems = transform_category(row)
        violations += [
            f"bronze_purchase_category line {row['source_row_number']}: {p}" for p in problems
        ]
        categories.append(category | {"bronze_id": row["id"]} | audit)

    kept: dict[str, dict] = {}  # record_hash -> first bronze row (A3: exact copies)
    copies: list[dict] = []
    for row in bronze_suppliers:
        if row["record_hash"] in kept:
            copies.append(row)
        else:
            kept[row["record_hash"]] = row
    suppliers, outcomes = [], []
    for row in kept.values():
        supplier, outcome, problems = transform_supplier(row, secret)
        violations += [f"bronze_supplier line {row['source_row_number']}: {p}" for p in problems]
        suppliers.append(supplier | {"bronze_id": row["id"]} | audit)
        outcomes.append(outcome | audit)
    keys = [s["fournisseur_key"] for s in suppliers]
    if len(set(keys)) != len(keys):
        violations.append("two distinct bronze rows share one fournisseur_id")
    source_batch_ids = f"bronze_supplier:{supplier_batch},bronze_purchase_category:{category_batch}"
    targets = (SilverPurchaseCategory, SilverSupplier, SilverSupplierOutcome, SilverQuarantine)
    if violations:
        error = DomainViolations(violations)
        log_failed(engine, targets, source_batch_ids, TRANSFORMATION_VERSION, str(error))
        raise error

    quarantine = [
        {
            "source_table": "bronze_supplier",
            "source_record_id": row["id"],
            "source_batch_id": row["batch_id"],
            "source_row_number": row["source_row_number"],
            "source_record_hash": row["record_hash"],
            "business_key": supplier_key(row["fournisseur_id"], secret),
            "kept_bronze_id": kept[row["record_hash"]]["id"],
            "reason_code": "duplicate_exact",
            "disposition": "merged",
            "reason_detail": f"exact copy of line {kept[row['record_hash']]['source_row_number']}",
            "rule_name": "keep_first_exact_copy",
            "rule_version": "v1",
            "payload": quarantine_payload(
                {k: v for k, v in row.items() if k in BronzeSupplier.__source_columns__}
            ),
        }
        for row in copies
    ]

    plan = [
        (SilverPurchaseCategory, categories, ("categorie_achat",), len(bronze_categories), 0),
        (SilverSupplier, suppliers, ("fournisseur_key",), len(bronze_suppliers), len(copies)),
        (SilverSupplierOutcome, outcomes, ("fournisseur_key",), len(bronze_suppliers), 0),
        (
            SilverQuarantine,
            quarantine,
            ("source_table", "source_record_id", "reason_code"),
            len(copies),
            0,
        ),
    ]
    return write_tables(engine, plan, source_batch_ids, TRANSFORMATION_VERSION)


if __name__ == "__main__":
    for table_name, table_counts in build_silver().items():
        print(f"{table_name:36s} {table_counts}")
