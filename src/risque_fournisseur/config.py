"""Single source of truth for project settings and business hypotheses.

Every value can be overridden by an environment variable prefixed with ``RF_`` (nested fields use
``__``), for example ``RF_HYPOTHESES__AUDITS_PER_YEAR__CENTRAL=500``. The justification of each
hypothesis lives in ``docs/cadrage/hypotheses.md``.
"""

from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_MARKER = "pyproject.toml"


def find_project_root(start: Path | None = None) -> Path:
    """Walk up from ``start`` (default: current directory) to the folder holding pyproject.toml."""
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / PROJECT_MARKER).is_file():
            return candidate
    raise FileNotFoundError(f"No {PROJECT_MARKER} found above {current}")


class Scenario(BaseModel):
    """Low / central / high values of a hypothesis; low is the least costly scenario."""

    low: float
    central: float
    high: float


class Hypotheses(BaseModel):
    """Business hypotheses H1 to H19 (docs/cadrage/hypotheses.md)."""

    audits_per_year: Scenario = Scenario(low=150, central=330, high=650)  # H1
    downtime_cost_eur_per_hour: Scenario = Scenario(
        low=50_000, central=100_000, high=200_000
    )  # H2a
    replacement_search_days: Scenario = Scenario(low=0, central=5, high=15)  # H2b
    safety_stock_days: Scenario = Scenario(low=10, central=5, high=2)  # H2c
    production_hours_per_day: Scenario = Scenario(low=8, central=16, high=24)  # H2d
    line_stop_share: Scenario = Scenario(low=0.10, central=0.20, high=0.40)  # H2e
    line_stop_days: Scenario = Scenario(low=3, central=5, high=10)  # H2f
    audit_cost_eur: Scenario = Scenario(low=1_500, central=3_000, high=6_000)  # H3
    review_cadence: str = "annual"  # H4
    # Graduated response (P4.12): audits for the top of the ranking, a lighter monitoring beyond.
    # For effectiveness and capacity, "low" is the scenario least favourable to the tool.
    buyer_hourly_cost_eur: Scenario = Scenario(low=60, central=75, high=90)  # H5
    audit_effectiveness: Scenario = Scenario(low=0.25, central=0.50, high=0.75)  # H6
    monitoring_effectiveness: Scenario = Scenario(low=0.10, central=0.20, high=0.30)  # H7
    buyers: int = 6  # H8: the 6 buyer codes of the data, treated as people (A8)
    buyer_hours_per_year: float = 1540  # H8: 220 days x 7 h
    monitoring_time_share: Scenario = Scenario(low=0.05, central=0.10, high=0.20)  # H8
    monitoring_hours_manual: Scenario = Scenario(low=6, central=4, high=2)  # H8, per supplier
    monitoring_hours_automated: Scenario = Scenario(low=2, central=1, high=0.5)  # H8, per supplier
    automation_setup_cost_eur: Scenario = Scenario(low=15_000, central=30_000, high=60_000)  # H9
    # a rupture in a category that does not stop a line: emergency purchase, buyer time (P4.12)
    noncritical_rupture_cost_eur: Scenario = Scenario(low=5_000, central=20_000, high=50_000)  # H10
    # Cost of the tool itself (2026-11-17, section 11), counted in the ROI of section 12.2.
    # H11 to H13 (availability, RPO, RTO) and H17 (hosting, 0 EUR more) are operating
    # requirements: they enter no calculation and are stated in the notebook (section 2.1).
    operating_days_per_year: Scenario = Scenario(low=23, central=31, high=39)  # H14
    internal_day_cost_eur: Scenario = Scenario(low=420, central=525, high=1_000)  # H15a
    provider_day_rate_eur: float = 1_000  # H15b, not sourced
    provider_days_per_year: float = 25  # H16, share of the 31 days of H14
    internal_days_per_year: float = 6  # H16
    maintenance_years: int = 3  # H16, also the horizon of the TCO
    build_days: Scenario = Scenario(low=56, central=56, high=66)  # H18, high: SRM doubled
    # Reference of the ROI (2026-11-24, plan 029): today the buyers pick the audits; with no data on
    # their criteria, their choice is modelled as random.
    current_audit_selection: Literal["random"] = "random"  # H19

    def expected_miss_cost_eur(
        self, rupture_given_risk: float, critical: bool = True, scenario: str = "central"
    ) -> float:
        """Expected cost of an at-risk supplier left unaudited (revised 2026-10-27, P4.12).

        Not every at-risk supplier breaks down: ``rupture_given_risk`` is the share that did,
        measured on the training set for the supplier's kind of category. In a critical category
        (criticality "Elevee") a share H2e of ruptures stops a line, at the cost H2; elsewhere a
        rupture costs H10 (emergency purchase, buyer time), as the fallback is assumed quick.
        """
        if critical:
            stop = getattr(self.line_stop_share, scenario) * self.rupture_cost_eur(scenario)
            return rupture_given_risk * stop
        return rupture_given_risk * getattr(self.noncritical_rupture_cost_eur, scenario)

    def monitoring_hours(self, regime: str, scenario: str = "central") -> float:
        """Buyer hours per monitored supplier and per year, ``regime`` "manual" or "automated"."""
        return getattr(getattr(self, f"monitoring_hours_{regime}"), scenario)

    def monitoring_capacity(self, regime: str, scenario: str = "central") -> float:
        """Suppliers the buyers can monitor per year (H8): available hours / hours per supplier."""
        available = (
            self.buyers * self.buyer_hours_per_year * getattr(self.monitoring_time_share, scenario)
        )
        return available / self.monitoring_hours(regime, scenario)

    def monitoring_cost_eur(self, regime: str, scenario: str = "central") -> float:
        """Cost of monitoring one supplier for a year (H5 x hours), setup cost excluded (H9)."""
        hourly_cost = getattr(self.buyer_hourly_cost_eur, scenario)
        return self.monitoring_hours(regime, scenario) * hourly_cost

    def tool_cost_eur_per_year(self, scenario: str = "central") -> float:
        """Yearly cost of the tool: TCO over the maintenance years, divided by the years.

        As in the ROI, "low" is the scenario least favourable to the tool: the build at its high
        estimate (H18) and every operating day of the high H14 at the provider rate (H15b).
        Central and high keep the central TCO: build (H18) plus maintenance (H16). Hosting adds
        nothing (H17).
        """
        rate, years = self.provider_day_rate_eur, self.maintenance_years
        if scenario == "low":
            return self.build_days.high * rate / years + self.operating_days_per_year.high * rate
        yearly = (
            self.provider_days_per_year * rate
            + self.internal_days_per_year * self.internal_day_cost_eur.central
        )
        return (self.build_days.central * rate + years * yearly) / years

    def rupture_cost_eur(self, scenario: str = "central") -> float:
        """Cost of a rupture that stops a line: stop days x hours per day x hourly cost (H2)."""
        return (
            getattr(self.line_stop_days, scenario)
            * getattr(self.production_hours_per_day, scenario)
            * getattr(self.downtime_cost_eur_per_hour, scenario)
        )


class Settings(BaseSettings):
    """Project settings, typed and overridable from the environment or a .env file."""

    # Partial update: overriding one nested field keeps the other defaults of its scenario.
    model_config = SettingsConfigDict(
        env_prefix="RF_",
        env_nested_delimiter="__",
        nested_model_default_partial_update=True,
        extra="ignore",
    )

    random_seed: int = 42
    data_dir_name: str = "dataset"
    gold_dir_name: str = "data/gold"  # exports read by the notebook (plans/004 § 6)
    snapshot_dir_name: str = "reports/snapshots"  # outputs of the illustrative cells (plans/005)
    # offline (default, the jury): the notebook never calls the stack; stack: we produce the outputs
    notebook_mode: Literal["offline", "stack"] = "offline"
    mlflow_tracking_uri: str = "http://localhost:5055"  # MLflow server of the stack (plans/006)
    extraction_date: date = date(2025, 6, 30)  # ambiguity A2
    target_col: str = "risque_defaut"
    regression_target_col: str = "delai_livraison_moyen_jours"
    id_col: str = "fournisseur_id"
    leakage_cols: tuple[str, ...] = ("mise_en_defaut_effective", "incident_rupture_constate")
    test_size: float = 0.2
    hypotheses: Hypotheses = Hypotheses()

    # Database (docker-compose.yml reads the same RF_DB_* keys from .env).
    db_host: str = "localhost"
    db_port: int = 5433
    db_name: str = "risque_fournisseur"
    db_user: str = "rf"
    db_password: SecretStr = SecretStr("")

    # Secret of the supplier key (HMAC-SHA256); no usable default: the silver build stops
    # without it.
    pseudonymisation_key: SecretStr = SecretStr("")

    # Scoring API (plans/018): no usable default key, every scoring request is refused without one.
    api_key: SecretStr = SecretStr("")
    # Cut-offs of the last panel scoring, read by the API; no identifier inside, versioned.
    panel_summary_path: str = "reports/panel/panel_summary.json"
    # Feedback service (plan 030): one key per role, no usable default (every request refused).
    feedback_key_entry: SecretStr = SecretStr("")  # buyers and auditors: enter decisions, audits
    feedback_key_review: SecretStr = SecretStr("")  # reviewer: validates what was entered
    # Grafana admin password (docker-compose.yml); read by the stack smoke tests only (plans/022).
    grafana_admin_password: SecretStr = SecretStr("")


@lru_cache
def get_settings() -> Settings:
    """Load settings once, reading the .env file at the project root when it exists."""
    try:
        env_file = find_project_root() / ".env"
    except FileNotFoundError:
        env_file = None
    return Settings(_env_file=env_file)
