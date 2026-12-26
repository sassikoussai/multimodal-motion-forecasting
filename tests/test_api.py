"""
tests/test_api.py
-----------------
Tests de l'API FastAPI via HTTP réel (`uvicorn` + `urllib.request`) :
  - GET /health
  - GET /model-info
  - GET /metrics (format Prometheus)
  - POST /predict (cas nominal, modalité sensor manquante, modalité trajectory manquante, entrée invalide)
  - POST /explain (bonus)
  - Benchmark léger de latence p50 / p95 et débit
"""

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

BASE_URL = "http://127.0.0.1:8012"


def _http(method: str, path: str, payload: dict | None = None):
    url = f"{BASE_URL}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read().decode("utf-8")
            try:
                return resp.status, json.loads(raw)
            except json.JSONDecodeError:
                return resp.status, raw
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


@pytest.fixture(scope="module", autouse=True)
def api_server():
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.api.app:app", "--host", "127.0.0.1", "--port", "8012"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    ready = False
    for _ in range(60):
        try:
            code, body = _http("GET", "/health")
            if code == 200 and body.get("status") == "ok":
                ready = True
                break
        except Exception:
            time.sleep(1)
    assert ready, "Le serveur uvicorn n'a pas démarré à temps."
    yield
    proc.terminate()
    proc.wait(timeout=10)


def _dummy_sensor():
    return np.random.randn(20, 7).round(4).tolist()


def _dummy_traj():
    return np.random.randn(20, 2).round(4).tolist()


def test_health():
    code, body = _http("GET", "/health")
    assert code == 200
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_model_info():
    code, body = _http("GET", "/model-info")
    assert code == 200
    assert body["model_name"] == "MotionForecastCrossAttention"
    assert body["alias"] == "champion"


def test_predict_nominal():
    code, body = _http("POST", "/predict", {"sensor": _dummy_sensor(), "trajectory": _dummy_traj()})
    assert code == 200
    assert len(body["prediction"]) == 30
    assert len(body["prediction"][0]) == 2
    assert body["modalities_used"] == ["sensor", "trajectory"]
    assert body["missing_modalities"] == []
    assert body["confidence"] == 0.90


def test_predict_missing_trajectory():
    code, body = _http("POST", "/predict", {"sensor": _dummy_sensor(), "trajectory": None})
    assert code == 200
    assert body["modalities_used"] == ["sensor"]
    assert body["missing_modalities"] == ["trajectory"]
    assert body["confidence"] < 0.90


def test_predict_missing_sensor():
    code, body = _http("POST", "/predict", {"sensor": None, "trajectory": _dummy_traj()})
    assert code == 200
    assert body["modalities_used"] == ["trajectory"]
    assert body["missing_modalities"] == ["sensor"]


def test_predict_invalid_input():
    code1, _ = _http("POST", "/predict", {"sensor": None, "trajectory": None})
    assert code1 == 422

    code2, _ = _http("POST", "/predict", {"sensor": [[1.0, 2.0]], "trajectory": _dummy_traj()})
    assert code2 == 422


def test_explain_and_metrics():
    code_e, body_e = _http("POST", "/explain", {"sensor": _dummy_sensor(), "trajectory": _dummy_traj()})
    assert code_e == 200
    assert "modality_shapley" in body_e

    code_m, body_m = _http("GET", "/metrics")
    assert code_m == 200
    assert "predict_requests_total" in body_m


def test_api_latency_and_throughput():
    """Mesure rapide de latence p50 / p95 et débit sur 30 requêtes HTTP."""
    payload = {"sensor": _dummy_sensor(), "trajectory": _dummy_traj()}
    latencies = []
    t_start = time.perf_counter()
    n_reqs = 30
    for _ in range(n_reqs):
        t0 = time.perf_counter()
        code, _ = _http("POST", "/predict", payload)
        assert code == 200
        latencies.append((time.perf_counter() - t0) * 1000.0)
    total_s = time.perf_counter() - t_start
    p50 = float(np.percentile(latencies, 50))
    p95 = float(np.percentile(latencies, 95))
    rps = n_reqs / total_s
    print(f"\nAPI HTTP Benchmark ({n_reqs} req): p50={p50:.2f}ms | p95={p95:.2f}ms | throughput={rps:.1f} req/s")
    assert p95 < 500.0
