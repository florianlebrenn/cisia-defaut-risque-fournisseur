"""Strict parsers for the silver layer (plans/003_silver_dataset.md, report P2.11 section 2.1).

Only the formats observed in the source are accepted, column by column. Any other writing raises
``InvalidFormat``: the build turns it into NULL and the reason ``invalid_format:<column>``, and the
raw value stays in bronze. Decimal columns require exactly one decimal digit, as in the source,
so that PostgreSQL never rounds a value silently. Unlike ``profiling.parse_number`` (a tolerant
probe for diagnosis), nothing is guessed here.
"""

import re
from decimal import Decimal

POINT = r"\d+\.\d"
COMMA = r"\d+,\d"
PERCENT = r"\d+\.\d%"
KEUR = r"\d+\.\d k€"
INTEGER = r"\d+"

# Formats observed per column (report P2.11, section 2.1); an empty cell is always allowed.
DECIMAL_FORMATS = {
    "sante_financiere_note": (POINT, COMMA),
    "note_audit_fournisseur": (POINT, COMMA),
    "capacite_production": (POINT, COMMA),
    "dependance_ca_pct": (POINT, COMMA, PERCENT),
    "retards_livraison_passes_pct": (POINT, COMMA, PERCENT),
    "taux_defaut_qualite_pct": (POINT, COMMA, PERCENT),
    "chiffre_affaires_keur": (POINT, COMMA, KEUR),
    "volume_annuel_keur": (POINT, COMMA, KEUR),
    "mise_en_defaut_effective": (POINT,),
    "taux_defaut_ref_pct": (POINT,),
}
INTEGER_COLUMNS = (
    "nb_litiges_12m",
    "nb_commandes_12m",
    "delai_paiement_convenu_jours",
    "delai_livraison_moyen_jours",
    "delai_ref_jours",
)
FLAG_VALUES = {
    "risque_defaut": {"0": False, "1": True},
    "incident_rupture_constate": {"0.0": False, "1.0": True},
}


class InvalidFormat(ValueError):
    """A non-empty value written in a format never observed for its column."""

    def __init__(self, column: str, raw: str):
        super().__init__(f"{column}: unexpected format {raw!r}")
        self.column = column
        self.raw = raw


def parse_decimal(column: str, raw: str) -> Decimal | None:
    """'47.3%' -> Decimal('47.3'), '13661,5' -> Decimal('13661.5'), '' -> None."""
    if raw == "":
        return None
    if not any(re.fullmatch(fmt, raw) for fmt in DECIMAL_FORMATS[column]):
        raise InvalidFormat(column, raw)
    return Decimal(raw.removesuffix(" k€").removesuffix("%").replace(",", "."))


def parse_integer(column: str, raw: str) -> int | None:
    """'35' -> 35, '' -> None; a sign, a decimal or a space is refused."""
    if column not in INTEGER_COLUMNS:
        raise KeyError(column)
    if raw == "":
        return None
    if not re.fullmatch(INTEGER, raw):
        raise InvalidFormat(column, raw)
    return int(raw)


def parse_flag(column: str, raw: str) -> bool:
    """Outcome flags: risque_defaut is written '0'/'1', incident_rupture_constate '0.0'/'1.0'."""
    try:
        return FLAG_VALUES[column][raw]
    except KeyError:
        if column not in FLAG_VALUES:
            raise
        raise InvalidFormat(column, raw) from None
