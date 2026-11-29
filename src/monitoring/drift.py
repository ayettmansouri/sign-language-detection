"""Detection de drift entre les donnees de reference (jeu de test) et la production.

Sans etiquettes en production, on surveille trois choses :
  * derive des DONNEES D'ENTREE : luminosite des images recues vs images de reference ;
  * derive des PREDICTIONS : distribution de la confiance maximale ;
  * proxies de DEGRADATION : confiance moyenne, taux de « aucune detection ».

Tests statistiques :
  * PSI (Population Stability Index) : < 0,1 stable, 0,1-0,2 derive moderee, > 0,2 derive nette ;
  * test de Kolmogorov-Smirnov a deux echantillons (p-value).
Une variable est declaree en derive si PSI > seuil ET p-value KS < seuil.

Le journal de production est ecrit par l'API (backend/app/monitoring.py) : une ligne JSON
par prediction, sans aucune image (ENF-07).

Usage :  python -m src.monitoring.drift --config params.yaml
"""

import argparse
import html
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
from scipy import stats as sp_stats

from src.utils.config import get, load_params

FEATURES = ("brightness", "top_confidence")


# ── Lecture des donnees ──────────────────────────────────────────────────────
def load_reference(path) -> Optional[dict]:
    p = Path(path)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def read_prediction_log(path, window: Optional[int] = None) -> list:
    """Lit le journal JSON Lines (fichier courant + fichiers tournants), ignore les lignes invalides.

    window : ne garde que les `window` predictions les plus recentes.
    """
    base = Path(path)
    files = sorted(base.parent.glob(base.name + ".*"), reverse=True) if base.parent.is_dir() else []
    files = [f for f in files if f.suffix[1:].isdigit()] + [base]  # .5 ... .1 puis le fichier courant
    entries = []
    for f in files:
        if not f.is_file():
            continue
        with open(f, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    entries.append(obj)
    return entries[-window:] if window else entries


# ── Statistiques ─────────────────────────────────────────────────────────────
def psi(reference: Iterable, current: Iterable, bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index (bornes quantiles de la reference)."""
    ref = np.asarray(list(reference), dtype=float)
    cur = np.asarray(list(current), dtype=float)
    if ref.size == 0 or cur.size == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if edges.size < 3:  # reference quasi constante : bornes regulieres sur l'etendue commune
        lo, hi = min(ref.min(), cur.min()), max(ref.max(), cur.max())
        if hi == lo:
            return 0.0
        edges = np.linspace(lo, hi, bins + 1)
    edges[0], edges[-1] = -np.inf, np.inf  # les valeurs hors plage de reference comptent
    p = np.histogram(ref, bins=edges)[0] / ref.size + eps
    q = np.histogram(cur, bins=edges)[0] / cur.size + eps
    return float(np.sum((q - p) * np.log(q / p)))


def categorical_psi(ref_counts: dict, cur_counts: dict, eps: float = 1e-4) -> float:
    labels = sorted(set(ref_counts) | set(cur_counts))
    rt, ct = sum(ref_counts.values()), sum(cur_counts.values())
    if not labels or rt == 0 or ct == 0:
        return float("nan")
    p = np.array([ref_counts.get(label, 0) / rt for label in labels]) + eps
    q = np.array([cur_counts.get(label, 0) / ct for label in labels]) + eps
    return float(np.sum((q - p) * np.log(q / p)))


def feature_drift(name: str, ref: list, cur: list, psi_threshold: float, ks_alpha: float) -> dict:
    ref_a, cur_a = np.asarray(ref, dtype=float), np.asarray(cur, dtype=float)
    if ref_a.size < 2 or cur_a.size < 2:
        return {"feature": name, "available": False, "drifted": False}
    ks = sp_stats.ks_2samp(ref_a, cur_a)
    value = psi(ref_a, cur_a)
    return {
        "feature": name,
        "available": True,
        "n_reference": int(ref_a.size),
        "n_current": int(cur_a.size),
        "ref_mean": round(float(ref_a.mean()), 4),
        "cur_mean": round(float(cur_a.mean()), 4),
        "psi": round(value, 4),
        "ks_stat": round(float(ks.statistic), 4),
        "ks_pvalue": float(ks.pvalue),
        "drifted": bool(value > psi_threshold and ks.pvalue < ks_alpha),
    }


# ── Calcul du rapport ────────────────────────────────────────────────────────
def compute_drift(reference: Optional[dict], entries: list, cfg: dict) -> dict:
    """Compare la production a la reference. `cfg` = section `monitoring` de params.yaml."""
    min_samples = int(cfg.get("min_samples", 100))
    report = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "n_samples": len(entries),
        "min_samples": min_samples,
        "features": {},
        "alerts": [],
        "drift_detected": False,
        "retrain_recommended": False,
    }
    if reference is None:
        report["status"] = "no_reference"
        return report
    if len(entries) < min_samples:
        report["status"] = "insufficient_data"
        return report

    psi_thr = float(cfg.get("psi_threshold", 0.2))
    ks_alpha = float(cfg.get("ks_pvalue", 0.01))

    cur = {
        "brightness": [e["brightness"] for e in entries if e.get("brightness") is not None],
        "top_confidence": [e["top_confidence"] for e in entries if e.get("top_confidence") is not None],
    }
    for name in FEATURES:
        report["features"][name] = feature_drift(name, reference.get(name, []), cur[name], psi_thr, ks_alpha)
        if report["features"][name]["drifted"]:
            report["alerts"].append(f"derive de « {name} » (PSI={report['features'][name]['psi']}, seuil {psi_thr})")

    # proxies de degradation (pas d'etiquettes en production)
    no_det = sum(1 for e in entries if not e.get("n_detections"))
    report["no_detection_rate"] = round(no_det / len(entries), 4)
    ref_rate = reference.get("no_detection_rate")
    report["reference_no_detection_rate"] = ref_rate
    max_increase = float(cfg.get("max_no_detection_increase", 0.2))
    if ref_rate is not None and report["no_detection_rate"] - ref_rate > max_increase:
        report["alerts"].append(
            f"taux « aucune detection » en hausse ({ref_rate:.0%} -> {report['no_detection_rate']:.0%})"
        )

    confs = cur["top_confidence"]
    report["mean_confidence"] = round(float(np.mean(confs)), 4) if confs else None
    min_conf = float(cfg.get("min_mean_confidence", 0.5))
    if confs and report["mean_confidence"] < min_conf:
        report["alerts"].append(f"confiance moyenne faible ({report['mean_confidence']} < {min_conf})")

    # derive des classes predites : information (une demo n'utilise pas les lettres uniformement)
    labels = Counter(e["top_label"] for e in entries if e.get("top_label"))
    ref_labels = reference.get("label_counts") or {}
    report["label_psi"] = round(categorical_psi(ref_labels, dict(labels)), 4) if ref_labels and labels else None
    report["label_counts"] = dict(sorted(labels.items()))

    lat = [e["inference_ms"] for e in entries if e.get("inference_ms") is not None]
    if lat:
        report["inference_ms_p50"] = round(float(np.percentile(lat, 50)), 2)
        report["inference_ms_p95"] = round(float(np.percentile(lat, 95)), 2)

    report["drift_detected"] = bool(report["alerts"])
    report["retrain_recommended"] = report["drift_detected"]
    report["status"] = "drift" if report["drift_detected"] else "ok"
    return report


# ── Rapport HTML ─────────────────────────────────────────────────────────────
def _hist_svg(ref: list, cur: list, bins: int = 12, w: int = 360, h: int = 90) -> str:
    if len(ref) < 2 or len(cur) < 2:
        return ""
    lo, hi = min(min(ref), min(cur)), max(max(ref), max(cur))
    if hi == lo:
        return ""
    edges = np.linspace(lo, hi, bins + 1)
    a = np.histogram(ref, bins=edges)[0] / len(ref)
    b = np.histogram(cur, bins=edges)[0] / len(cur)
    top = max(a.max(), b.max()) or 1.0
    bw = w / bins
    bars = []
    for i in range(bins):
        for k, (vals, color) in enumerate(((a, "#1F4E79"), (b, "#D9822B"))):
            bh = vals[i] / top * (h - 4)
            bars.append(
                f'<rect x="{i * bw + k * bw / 2:.1f}" y="{h - bh:.1f}" width="{bw / 2 - 1:.1f}" '
                f'height="{bh:.1f}" fill="{color}"/>'
            )
    return f'<svg width="{w}" height="{h}" role="img">{"".join(bars)}</svg>'


def render_html(report: dict, reference: Optional[dict], entries: list) -> str:
    status = report.get("status", "?")
    colors = {"ok": "#1d7a46", "drift": "#b3261e", "insufficient_data": "#8a6d00", "no_reference": "#8a6d00"}
    rows = []
    for name, f in report.get("features", {}).items():
        if not f.get("available"):
            continue
        ref_vals = (reference or {}).get(name, [])
        cur_vals = [e[name] for e in entries if e.get(name) is not None]
        rows.append(
            f"<tr><td>{html.escape(name)}</td><td>{f['ref_mean']}</td><td>{f['cur_mean']}</td>"
            f"<td>{f['psi']}</td><td>{f['ks_pvalue']:.2e}</td>"
            f"<td>{'<b style=color:#b3261e>OUI</b>' if f['drifted'] else 'non'}</td>"
            f"<td>{_hist_svg(ref_vals, cur_vals)}</td></tr>"
        )
    alerts = "".join(f"<li>{html.escape(a)}</li>" for a in report.get("alerts", [])) or "<li>Aucune alerte</li>"
    extra = {
        k: report.get(k)
        for k in (
            "n_samples",
            "mean_confidence",
            "no_detection_rate",
            "label_psi",
            "inference_ms_p50",
            "inference_ms_p95",
        )
    }
    kv = "".join(f"<tr><td>{k}</td><td>{html.escape(str(v))}</td></tr>" for k, v in extra.items())
    return f"""<!doctype html><html lang="fr"><head><meta charset="utf-8"><title>Rapport de monitoring</title>
<style>body{{font:15px/1.5 system-ui,sans-serif;max-width:920px;margin:2rem auto;padding:0 1rem;color:#17202a}}
table{{border-collapse:collapse;width:100%;margin:1rem 0}}td,th{{border-bottom:1px solid #d5dce3;padding:.4rem .6rem;text-align:left}}
th{{background:#1F4E79;color:#fff}}.s{{display:inline-block;padding:.2rem .7rem;border-radius:1rem;color:#fff;background:{colors.get(status, "#555")}}}
.legend span{{display:inline-block;width:.9rem;height:.9rem;margin:0 .3rem 0 1rem;vertical-align:middle}}</style></head><body>
<h1>Rapport de monitoring du modele</h1>
<p>Verifie le {html.escape(report["checked_at"])} &middot; statut : <span class="s">{html.escape(status)}</span></p>
<h2>Alertes</h2><ul>{alerts}</ul>
<h2>Derive des variables</h2>
<p class="legend"><span style="background:#1F4E79"></span>reference (jeu de test)<span style="background:#D9822B"></span>production</p>
<table><tr><th>Variable</th><th>Moy. ref.</th><th>Moy. prod.</th><th>PSI</th><th>p-value KS</th><th>Derive</th><th>Distribution</th></tr>
{"".join(rows) or '<tr><td colspan="7">Donnees insuffisantes ou reference absente.</td></tr>'}</table>
<h2>Indicateurs de production</h2><table>{kv}</table>
<p style="color:#666">PSI &lt; 0,1 stable &middot; 0,1-0,2 derive moderee &middot; &gt; 0,2 derive nette. Une variable est en derive si PSI &gt; seuil et p-value KS &lt; seuil.</p>
</body></html>"""


def write_report(report: dict, reference: Optional[dict], entries: list, out_dir) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "drift_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "drift_report.html").write_text(render_html(report, reference, entries), encoding="utf-8")
    return {"json": str(out / "drift_report.json"), "html": str(out / "drift_report.html")}


def run_check(params: dict) -> tuple:
    """Lit reference + journal, calcule le drift, ecrit le rapport. Retourne (rapport, chemins)."""
    cfg = params.get("monitoring", {})
    reference = load_reference(get(params, "monitoring.reference_path", "reports/monitoring/reference.json"))
    entries = read_prediction_log(
        get(params, "monitoring.log_path", "logs/predictions.jsonl"), window=cfg.get("window_size") or None
    )
    report = compute_drift(reference, entries, cfg)
    paths = write_report(report, reference, entries, get(params, "monitoring.report_dir", "reports/monitoring"))
    return report, paths


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="params.yaml")
    ap.add_argument("--fail-on-drift", action="store_true", help="code de sortie 2 si un drift est detecte")
    args = ap.parse_args(argv)
    report, paths = run_check(load_params(args.config))
    print(f"statut={report['status']}  echantillons={report['n_samples']}  alertes={report['alerts']}")
    print(f"rapport : {paths['html']}")
    return 2 if (args.fail_on_drift and report["drift_detected"]) else 0


if __name__ == "__main__":
    sys.exit(main())
