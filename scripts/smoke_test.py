#!/usr/bin/env python3
"""Smoke test d'un deploiement (stdlib uniquement) : /health, /predict, /metrics.

Usage :  python scripts/smoke_test.py http://localhost:8000 [--allow-no-model] [--retries 20]
Code de sortie 0 = deploiement sain ; 1 = echec (le script de deploiement declenche alors le rollback).
"""

import argparse
import json
import struct
import sys
import time
import urllib.error
import urllib.request
import uuid
import zlib


def tiny_png(size: int = 64) -> bytes:
    """PNG gris genere sans dependance (le test ne depend ni de Pillow ni d'un fichier)."""
    row = b"\x00" + bytes([128]) * (size * 3)
    raw = row * size

    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def get(url: str, timeout: float = 10.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.read()


def post_image(url: str, payload: bytes, timeout: float = 30.0):
    boundary = uuid.uuid4().hex
    body = (
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="smoke.png"\r\n'
            f"Content-Type: image/png\r\n\r\n"
        ).encode()
        + payload
        + f"\r\n--{boundary}--\r\n".encode()
    )
    req = urllib.request.Request(url, data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


def wait_healthy(base: str, retries: int, delay: float) -> dict:
    last = None
    for _ in range(retries):
        try:
            status, body = get(f"{base}/health")
            if status == 200:
                return json.loads(body)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            last = exc
        time.sleep(delay)
    raise SystemExit(f"[FAIL] /health injoignable apres {retries} essais ({last})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("base_url")
    ap.add_argument("--retries", type=int, default=20)
    ap.add_argument("--delay", type=float, default=3.0)
    ap.add_argument("--allow-no-model", action="store_true", help="n'exige pas de modele charge (CI sans poids)")
    args = ap.parse_args(argv)
    base = args.base_url.rstrip("/")

    health = wait_healthy(base, args.retries, args.delay)
    print(f"[OK] /health : {health}")
    if not health.get("model_loaded"):
        if args.allow_no_model:
            print("[WARN] modele non charge (autorise)")
            return 0
        print("[FAIL] modele non charge")
        return 1

    try:
        status, body = post_image(f"{base}/predict", tiny_png())
        data = json.loads(body)
        assert status == 200 and isinstance(data.get("detections"), list), data
        print(f"[OK] /predict : {len(data['detections'])} detection(s), {data.get('inference_time_ms')} ms")
        _, metrics = get(f"{base}/metrics")
        assert b"asl_requests_total" in metrics
        print("[OK] /metrics expose asl_requests_total")
    except (AssertionError, urllib.error.URLError, ValueError, OSError) as exc:
        print(f"[FAIL] {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
