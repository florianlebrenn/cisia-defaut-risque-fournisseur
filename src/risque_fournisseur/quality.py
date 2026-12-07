"""Row confidence scoring for the supplier bronze tables (plans/002_confidence_columns.md).

Each row starts at 100; every reason found removes its penalty (floor 0). A reason always names its
column (``missing_value:sante_financiere_note``). Optional columns left empty (region outside
France, comment) are never penalised. The status is derived from the score, never stored.
"""

import math
from collections import Counter
from datetime import UTC, datetime

from sqlalchemy import Engine, bindparam, select, update

from risque_fournisseur.categories import SUPPLIER_CATALOGUES
from risque_fournisseur.dates import parse_date
from risque_fournisseur.db import get_engine
from risque_fournisseur.db.models import BronzeSupplier, BronzeSupplierSample
from risque_fournisseur.profiling import parse_number

RULES_VERSION = "confidence v1"

# Controlled vocabulary, in reporting order, with its penalty.
PENALTIES = {
    "invalid_format": 40,
    "invalid_domain": 40,
    "missing_value": 20,
    "duplicate_key_suspicion": 15,
    "deducible_value": 0,
    "recomputed_value": 0,
    "capped_value": 0,
}

REQUIRED_MEASURES = (
    "sante_financiere_note",
    "dependance_ca_pct",
    "retards_livraison_passes_pct",
    "taux_defaut_qualite_pct",
    "note_audit_fournisseur",
    "capacite_production",
    "volume_annuel_keur",
)
SCORE_0_100 = (
    "sante_financiere_note",
    "dependance_ca_pct",
    "retards_livraison_passes_pct",
    "taux_defaut_qualite_pct",
    "note_audit_fournisseur",
    "capacite_production",
)
NON_NEGATIVE = (
    "chiffre_affaires_keur",
    "volume_annuel_keur",
    "anciennete_relation_ans",
    "nb_litiges_12m",
    "nb_commandes_12m",
    "delai_paiement_convenu_jours",
)
NUMERIC = tuple(dict.fromkeys(REQUIRED_MEASURES + NON_NEGATIVE))
CAPS = {"chiffre_affaires_keur": 500_000.0, "volume_annuel_keur": 50_000.0}


def _empty(value: str) -> bool:
    return value.strip() == ""


def row_reasons(row: dict, duplicated_ids: set[str]) -> list[str]:
    """All reasons that apply to one raw supplier row, in vocabulary order."""
    found: dict[str, list[str]] = {code: [] for code in PENALTIES}
    numbers = {c: parse_number(row[c]) for c in NUMERIC if not _empty(row[c])}

    if not _empty(row["date_referencement"]) and parse_date(row["date_referencement"]) is None:
        found["invalid_format"].append("date_referencement")
    found["invalid_format"] += [c for c, v in numbers.items() if math.isnan(v)]

    for column, catalogue in SUPPLIER_CATALOGUES.items():
        if not _empty(row[column]) and catalogue.canonical(row[column]) is None:
            found["invalid_domain"].append(column)
    found["invalid_domain"] += [
        c for c in SCORE_0_100 if c in numbers and not 0 <= numbers[c] <= 100
    ]
    found["invalid_domain"] += [c for c in NON_NEGATIVE if c in numbers and numbers[c] < 0]

    found["missing_value"] += [c for c in REQUIRED_MEASURES if _empty(row[c])]
    if _empty(row["pays_siege"]):
        target = "missing_value" if _empty(row["region_siege"]) else "deducible_value"
        found[target].append("pays_siege")

    if row["fournisseur_id"] in duplicated_ids:
        found["duplicate_key_suspicion"].append("fournisseur_id")
    if _empty(row["anciennete_relation_ans"]) and parse_date(row["date_referencement"]):
        found["recomputed_value"].append("anciennete_relation_ans")
    found["capped_value"] += [c for c, cap in CAPS.items() if numbers.get(c) == cap]

    return [f"{code}:{column}" for code, columns in found.items() for column in columns]


def score(reasons: list[str]) -> int:
    return max(0, 100 - sum(PENALTIES[reason.split(":")[0]] for reason in reasons))


def status(confidence_score: int) -> str:
    """Status derived from the score: valid (100), warning (60-99), invalid (0-59)."""
    if confidence_score == 100:
        return "valid"
    return "warning" if confidence_score >= 60 else "invalid"


def score_table(model: type, engine: Engine | None = None) -> Counter:
    """Score every row of a supplier bronze table; return the count of rows per status."""
    engine = engine or get_engine()
    table = model.__table__
    source = list(model.__source_columns__)
    with engine.begin() as connection:
        rows = connection.execute(
            select(table.c.id, table.c.batch_id, *(table.c[c] for c in source))
        ).all()
        per_batch = Counter((r.batch_id, r.fournisseur_id) for r in rows)
        updates, statuses = [], Counter()
        scored_at = datetime.now(UTC)
        for r in rows:
            duplicated = (
                {r.fournisseur_id} if per_batch[(r.batch_id, r.fournisseur_id)] > 1 else set()
            )
            reasons = row_reasons({c: getattr(r, c) for c in source}, duplicated)
            value = score(reasons)
            statuses[status(value)] += 1
            updates.append(
                {
                    "b_id": r.id,
                    "b_score": value,
                    "b_comment": "; ".join(reasons) or None,
                    "b_version": RULES_VERSION,
                    "b_at": scored_at,
                }
            )
        if updates:
            connection.execute(
                update(table)
                .where(table.c.id == bindparam("b_id"))
                .values(
                    confidence_score=bindparam("b_score"),
                    confidence_comment=bindparam("b_comment"),
                    confidence_rules_version=bindparam("b_version"),
                    confidence_scored_at=bindparam("b_at"),
                ),
                updates,
            )
    return statuses


def score_all(engine: Engine | None = None) -> dict[str, Counter]:
    return {
        m.__table__.fullname: score_table(m, engine) for m in (BronzeSupplier, BronzeSupplierSample)
    }


if __name__ == "__main__":
    for table_name, counts in score_all().items():
        print(table_name, dict(sorted(counts.items())))
