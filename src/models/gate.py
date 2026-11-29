"""Quality gate : decide si un modele est assez bon pour etre mis en staging / production."""


def check_gate(metrics: dict, gate: dict) -> dict:
    failures = []
    checks = [
        ("map50", "min_map50", lambda v, t: v >= t, ">="),
        ("map50_95", "min_map50_95", lambda v, t: v >= t, ">="),
        ("latency_ms_p95", "max_latency_ms_p95", lambda v, t: v <= t, "<="),
    ]
    for metric, key, ok, symbol in checks:
        threshold = gate.get(key)
        value = metrics.get(metric)
        if threshold is None:
            continue
        if value is None:
            failures.append(f"{metric} manquante")
        elif not ok(value, threshold):
            failures.append(f"{metric}={value:.4g} (attendu {symbol} {threshold})")
    return {"passed": not failures, "failures": failures, "thresholds": dict(gate)}
