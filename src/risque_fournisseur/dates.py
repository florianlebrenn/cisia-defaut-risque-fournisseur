"""Referencing dates: recognise the format by its shape, then validate with a real calendar.

A regular expression checks the form only (``2025-02-30`` matches ``\\d{4}-\\d{2}-\\d{2}``); the
value is accepted only if ``datetime.date`` can build it. Month names are mapped explicitly rather
than through ``strptime('%b')``, whose result depends on the machine's locale.
"""

import re
from datetime import date

# Weekday names used by the source, Monday first (``date.weekday()`` order).
WEEKDAYS_FR = ("lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche")
MONTHS_EN = {
    m: i
    for i, m in enumerate(
        ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"),
        start=1,
    )
}

FORMATS = {
    "AAAA-MM-JJ": re.compile(r"^(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})$"),
    "JJ/MM/AAAA": re.compile(r"^(?P<d>\d{2})/(?P<m>\d{2})/(?P<y>\d{4})$"),
    "JJ Mon AAAA": re.compile(r"^(?P<d>\d{1,2}) (?P<mon>[A-Za-z]{3}) (?P<y>\d{4})$"),
}


def date_format(value: str) -> str:
    """Name of the format the value has the shape of, or 'unknown' (shape only, not validity)."""
    for name, pattern in FORMATS.items():
        if pattern.match(value.strip()):
            return name
    return "unknown"


def parse_date(value: str) -> date | None:
    """Parse one of the three source formats with a real calendar; None if impossible."""
    for pattern in FORMATS.values():
        match = pattern.match(value.strip())
        if not match:
            continue
        parts = match.groupdict()
        month = int(parts["m"]) if "m" in parts else MONTHS_EN.get(parts["mon"].lower())
        if month is None:
            return None
        try:
            return date(int(parts["y"]), month, int(parts["d"]))
        except ValueError:
            return None
    return None


def weekday_fr(day: date) -> str:
    """French weekday name of a date, as written in the source (lowercase)."""
    return WEEKDAYS_FR[day.weekday()]
