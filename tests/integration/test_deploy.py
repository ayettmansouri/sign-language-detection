import os
import shutil
import socket
import stat
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

from scripts import smoke_test
from src.utils.synthetic import make_fake_onnx

ROOT = Path(__file__).resolve().parents[2]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def server(tmp_path):
    model = make_fake_onnx(tmp_path / "best.onnx")
    port = free_port()
    env = {
        **os.environ,
        "MODEL_PATH": str(model),
        "MODEL_INFO_PATH": str(tmp_path / "none.json"),
        "PREDICTION_LOG_ENABLED": "0",
        "INPUT_SIZE": "416",
    }
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--port", str(port)],
        cwd=ROOT / "backend",
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{port}"
    for _ in range(60):
        try:
            urllib.request.urlopen(base + "/health", timeout=1)
            break
        except OSError:
            time.sleep(0.5)
    yield base, port
    proc.terminate()
    proc.wait(timeout=10)


def test_smoke_test_passes_against_live_server(server):
    base, _ = server
    assert smoke_test.main([base, "--retries", "2", "--delay", "0.5"]) == 0


def test_smoke_test_fails_when_server_is_down():
    with pytest.raises(SystemExit):
        smoke_test.main([f"http://127.0.0.1:{free_port()}", "--retries", "1", "--delay", "0.1"])


def _fake_docker(bin_dir: Path, log: Path) -> None:
    exe = bin_dir / "docker"
    exe.write_text(f'#!/bin/sh\necho "TAG=$IMAGE_TAG $*" >> {log}\n')
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)


def _sandbox(tmp_path: Path, port: int) -> tuple:
    work = tmp_path / "work"
    (work / "scripts").mkdir(parents=True)
    (work / "envs").mkdir()
    for name in ("deploy.sh", "smoke_test.py"):
        shutil.copy(ROOT / "scripts" / name, work / "scripts" / name)
    (work / "envs" / "staging.env").write_text(f"BACKEND_PORT={port}\n")
    (work / "docker-compose.yml").write_text("")
    (work / "docker-compose.deploy.yml").write_text("")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "docker.log"
    _fake_docker(bin_dir, log)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}
    return work, env, log


def run_deploy(work, env, tag):
    return subprocess.run(
        ["bash", "scripts/deploy.sh", "staging", tag], cwd=work, env=env, capture_output=True, text=True, timeout=120
    )


# deploy.sh s'execute sur les serveurs Linux : ce test (faux `docker` en script sh, PATH separe par ":")
# n'a de sens que sous Linux/macOS. Sous Windows, `bash` pointe vers WSL et le test echoue sans rapport avec le code.
@pytest.mark.skipif(sys.platform == "win32" or shutil.which("bash") is None, reason="necessite bash sous Linux/macOS")
def test_deploy_success_records_tag_then_failure_rolls_back(server, tmp_path):
    base, port = server
    work, env, log = _sandbox(tmp_path, port)

    ok = run_deploy(work, env, "v1")
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert (work / ".deploy" / "staging.tag").read_text().strip() == "v1"

    # le service devient injoignable : v2 echoue au smoke test -> retour a v1
    dead_port = free_port()
    (work / "envs" / "staging.env").write_text(f"BACKEND_PORT={dead_port}\n")
    env["SMOKE_RETRIES"] = "1"
    bad = run_deploy(work, env, "v2")
    assert bad.returncode == 1
    assert "ROLLBACK vers v1" in bad.stderr
    assert (work / ".deploy" / "staging.tag").read_text().strip() == "v1"  # v2 jamais enregistre
    calls = log.read_text()
    assert "TAG=v2" in calls and calls.strip().splitlines()[-1].startswith("TAG=v1")
