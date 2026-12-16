"""Exporteur Prometheus du drift : recalcule periodiquement le rapport et publie des metriques.

Prometheus scrape http://<hote>:8001/metrics ; les regles d'alerte
(configs/alert_rules.yml) se declenchent sur `asl_drift_detected`.

Usage :  python -m src.monitoring.exporter --config params.yaml --port 8001
         python -m src.monitoring.exporter --once      # une verification, puis sortie
"""

import argparse
import logging
import sys
import time

from prometheus_client import CollectorRegistry, Gauge, start_http_server

from src.monitoring.drift import FEATURES, run_check
from src.utils.config import get, load_params

log = logging.getLogger("drift-exporter")


class DriftMetrics:
    """Jeu de gauges Prometheus alimente a partir d'un rapport de drift."""

    def __init__(self, registry: CollectorRegistry):
        self.detected = Gauge("asl_drift_detected", "1 si un drift ou une degradation est detecte", registry=registry)
        self.retrain = Gauge("asl_retrain_recommended", "1 si un reentrainement est recommande", registry=registry)
        self.data_ready = Gauge("asl_drift_data_ready", "1 si assez de predictions pour conclure", registry=registry)
        self.samples = Gauge("asl_drift_samples", "Predictions analysees", registry=registry)
        self.psi = Gauge("asl_drift_psi", "PSI par variable", ["feature"], registry=registry)
        self.ks_p = Gauge("asl_drift_ks_pvalue", "p-value KS par variable", ["feature"], registry=registry)
        self.mean_conf = Gauge("asl_prod_mean_confidence", "Confiance moyenne en production", registry=registry)
        self.no_det = Gauge("asl_prod_no_detection_rate", "Taux d'images sans detection", registry=registry)
        self.last_check = Gauge(
            "asl_drift_last_check_timestamp", "Horodatage de la derniere verification", registry=registry
        )

    def update(self, report: dict) -> None:
        ready = report.get("status") in ("ok", "drift")
        self.data_ready.set(1 if ready else 0)
        self.samples.set(report.get("n_samples", 0))
        self.detected.set(1 if report.get("drift_detected") else 0)
        self.retrain.set(1 if report.get("retrain_recommended") else 0)
        self.last_check.set(time.time())
        for name in FEATURES:
            f = report.get("features", {}).get(name, {})
            if f.get("available"):
                self.psi.labels(feature=name).set(f["psi"])
                self.ks_p.labels(feature=name).set(f["ks_pvalue"])
        if report.get("mean_confidence") is not None:
            self.mean_conf.set(report["mean_confidence"])
        if report.get("no_detection_rate") is not None:
            self.no_det.set(report["no_detection_rate"])


def check_once(params: dict, metrics: DriftMetrics) -> dict:
    report, _ = run_check(params)
    metrics.update(report)
    log.info("drift status=%s samples=%s alerts=%s", report["status"], report["n_samples"], report["alerts"])
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="params.yaml")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--interval", type=int, default=None, help="secondes entre deux verifications")
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    params = load_params(args.config)
    interval = args.interval or int(get(params, "monitoring.interval_seconds", 60))
    registry = CollectorRegistry()
    metrics = DriftMetrics(registry)

    if args.once:
        check_once(params, metrics)
        return 0

    start_http_server(args.port, registry=registry)
    log.info("exporteur de drift sur :%s (verification toutes les %ss)", args.port, interval)
    while True:
        try:
            check_once(params, metrics)
        except Exception:  # noqa: BLE001 - l'exporteur ne doit jamais s'arreter
            log.exception("echec de la verification de drift")
        time.sleep(interval)


if __name__ == "__main__":
    sys.exit(main())
