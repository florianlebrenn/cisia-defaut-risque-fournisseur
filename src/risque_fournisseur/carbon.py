"""Energy and carbon of a named computing step, with CodeCarbon (P4.10).

The country is declared (France), never guessed from a network lookup: the carbon intensity of the
electricity mix differs by a factor of about nine between countries. On this machine CodeCarbon has
no power sensor: it estimates the CPU power from the CPU load and a default reference power, and the
RAM power from its size. Both kWh and gCO2eq are therefore estimates, an order of magnitude only.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

COUNTRY = "FRA"
# CodeCarbon detects the hardware once per process and reuses it: from the second tracker on, the
# "generic reference" flag reads False although the reference is unchanged (measured: 85 W, flag
# True then False). The first reading of the process is the reliable one, and is kept.
_FIRST_CPU_READING: dict | None = None


@dataclass
class Measurement:
    step: str
    seconds: float = 0.0
    kwh: float = 0.0
    grams_co2: float = 0.0
    cpu_method: str = ""  # "cpu_load" when there is no power sensor: power = load x reference
    reference_watts: float | None = None
    generic_reference: bool | None = None  # True: a default reference, not this CPU's own
    country: str = ""


@contextmanager
def measure(step: str) -> Iterator[Measurement]:
    """``with measure("search xgboost") as m: ...``; read ``m`` after the block, not inside."""
    from codecarbon import OfflineEmissionsTracker

    logging.getLogger("codecarbon").setLevel(logging.ERROR)  # its INFO lines would fill the output
    result = Measurement(step)
    tracker = OfflineEmissionsTracker(
        project_name=step,
        country_iso_code=COUNTRY,
        save_to_file=False,
        log_level="error",
        allow_multiple_runs=True,
    )
    tracker.start()
    try:
        yield result
    finally:
        kilograms = tracker.stop() or 0.0
        data = tracker.final_emissions_data
        result.seconds = float(data.duration)
        result.kwh = float(data.energy_consumed)
        result.grams_co2 = 1000 * float(kilograms)
        result.country = str(data.country_name)
        # read from CodeCarbon's CPU component (private attributes: "unknown" if they move)
        global _FIRST_CPU_READING
        if _FIRST_CPU_READING is None:
            components = getattr(tracker, "_hardware", [])
            cpu = next((c for c in components if type(c).__name__ == "CPU"), None)
            _FIRST_CPU_READING = {
                "cpu_method": str(getattr(cpu, "_mode", "unknown")),
                "reference_watts": getattr(cpu, "_tdp", None),
                "generic_reference": getattr(cpu, "_is_generic_tdp", None),
            }
        result.cpu_method = _FIRST_CPU_READING["cpu_method"]
        result.reference_watts = _FIRST_CPU_READING["reference_watts"]
        result.generic_reference = _FIRST_CPU_READING["generic_reference"]
