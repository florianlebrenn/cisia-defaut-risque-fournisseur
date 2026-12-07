"""Prometheus exporter of the drift report (P5.10): reads the latest report at every scrape.

The report (``reports/drift/drift_latest.json``) holds aggregates only, no supplier. The exporter
re-reads it at each scrape, so a new report shows up without a restart. Without a report, it says so
(``rf_drift_report_present 0``) rather than inventing a value.

    python -m risque_fournisseur.drift_exporter          # serves http://0.0.0.0:9109/metrics
"""

import json
import time
from datetime import datetime
from pathlib import Path

from prometheus_client import start_http_server
from prometheus_client.core import REGISTRY, GaugeMetricFamily
from prometheus_client.registry import Collector

from risque_fournisseur.config import find_project_root

PORT = 9109
REPORT = Path("reports/drift/drift_latest.json")


class DriftCollector(Collector):
    def __init__(self, path: Path):
        self.path = path

    def collect(self):
        present = GaugeMetricFamily("rf_drift_report_present", "1 when a drift report is available")
        if not self.path.is_file():
            present.add_metric([], 0)
            yield present
            return
        report = json.loads(self.path.read_text(encoding="utf-8"))
        present.add_metric([], 1)
        yield present
        psi = GaugeMetricFamily(
            "rf_drift_psi",
            "PSI of a monitored variable against the training reference",
            labels=["feature"],
        )
        for feature, value in report["psi"].items():
            psi.add_metric([feature], value)
        yield psi
        alert = GaugeMetricFamily(
            "rf_drift_alert", "1 when a monitored input or the score has a PSI >= 0.25"
        )
        alert.add_metric([], report["alert"])
        yield alert
        computed = GaugeMetricFamily(
            "rf_drift_computed_timestamp_seconds", "When the drift report was computed (Unix time)"
        )
        computed.add_metric([], datetime.fromisoformat(report["computed_at"]).timestamp())
        yield computed
        rows = GaugeMetricFamily("rf_drift_window_rows", "Suppliers in the drift window")
        rows.add_metric([], report["rows_window"])
        yield rows


def main() -> None:
    REGISTRY.register(DriftCollector(find_project_root() / REPORT))
    start_http_server(PORT)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
