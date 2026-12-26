"""
src/api/app.py
--------------
Tâche 6 — Partie B : API REST FastAPI pour la prédiction de trajectoire multimodale.

Endpoints :
  - POST /predict     : prédiction (sensor et/ou trajectory), gestion modalité manquante
  - POST /explain     : explication Shapley + importance des capteurs (IG)
  - GET  /health      : état du service et du modèle chargé
  - GET  /model-info  : version, métriques de référence, lien model card
  - GET  /metrics     : métriques techniques au format Prometheus

Lancement :
  uvicorn src.api.app:app --host 0.0.0.0 --port 8000
"""

import json
import os
import time
from contextlib import asynccontextmanager
from typing import Dict, List, Optional

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field, model_validator

from src.explain import SENSOR_COLS, integrated_gradients
from src.serving.export import MODEL_ALIAS, MODEL_NAME, TORCHSCRIPT_PATH, ensure_registry_alias_and_load, export_torchscript
from src.serving.preprocess import load_norm_stats, preprocess_sample

# ---------------------------------------------------------------------------
# Métriques Prometheus
# ---------------------------------------------------------------------------
REQ_COUNT = Counter("predict_requests_total", "Nombre total de requêtes /predict", ["status"])
ERR_COUNT = Counter("predict_errors_total", "Nombre total d'erreurs d'inférence")
MISSING_MOD_COUNT = Counter("predict_missing_modality_total", "Requêtes avec modalité manquante", ["modality"])
REQ_LATENCY = Histogram("predict_latency_seconds", "Latence de /predict en secondes")

INFERENCE_LOG_PATH = os.getenv("INFERENCE_LOG_PATH", "reports/inference_log.jsonl")


# ---------------------------------------------------------------------------
# Schémas Pydantic
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    sensor: Optional[List[List[float]]] = Field(
        default=None,
        description="Série temporelle capteurs de forme (20, 7) : [rel_x, rel_y, vx, vy, ax, ay, yaw_rate]",
    )
    trajectory: Optional[List[List[float]]] = Field(
        default=None,
        description="Trajectoire historique de forme (20, 2) : [rel_x, rel_y]",
    )

    @model_validator(mode="after")
    def validate_shapes(self):
        if self.sensor is None and self.trajectory is None:
            raise ValueError("Au moins une modalité ('sensor' ou 'trajectory') doit être fournie.")
        if self.sensor is not None:
            if len(self.sensor) != 20 or any(len(row) != 7 for row in self.sensor):
                raise ValueError("La modalité 'sensor' doit avoir exactement la forme (20, 7).")
        if self.trajectory is not None:
            if len(self.trajectory) != 20 or any(len(row) != 2 for row in self.trajectory):
                raise ValueError("La modalité 'trajectory' doit avoir exactement la forme (20, 2).")
        return self


class PredictResponse(BaseModel):
    prediction: List[List[float]]
    confidence: float
    modalities_used: List[str]
    missing_modalities: List[str]
    model_version: str
    latency_ms: float


class ExplainResponse(BaseModel):
    modality_shapley: Dict[str, float]
    sensor_channel_importance: Dict[str, float]
    modalities_used: List[str]
    model_version: str


# ---------------------------------------------------------------------------
# État global du modèle (chargé au démarrage)
# ---------------------------------------------------------------------------
STATE: Dict[str, object] = {}


def load_serving_state():
    """Charge le modèle TorchScript + modèle PyTorch (pour /explain) depuis MLflow Registry."""
    if not os.path.exists(TORCHSCRIPT_PATH):
        export_torchscript(TORCHSCRIPT_PATH)

    ts_model = torch.jit.load(TORCHSCRIPT_PATH)
    ts_model.eval()

    try:
        pt_model, version = ensure_registry_alias_and_load()
    except Exception:
        pt_model, version = None, "1"

    mean, std = load_norm_stats("data/processed/norm.json")
    STATE["ts_model"] = ts_model
    STATE["pt_model"] = pt_model
    STATE["mean"] = mean
    STATE["std"] = std
    STATE["version"] = f"{MODEL_NAME}@{MODEL_ALIAS}:v{version}"
    STATE["loaded"] = True


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_serving_state()
    yield


app = FastAPI(
    title="Multimodal Motion Forecasting API",
    description="API d'inférence pour la prédiction de trajectoire NuScenes (Tâche 6)",
    version="1.0.0",
    lifespan=lifespan,
)


def _ensure_loaded():
    if not STATE.get("loaded"):
        load_serving_state()


def _log_inference_summary(batch_inputs: dict, missing: List[str], pred: np.ndarray, latency_ms: float):
    """Journalise des statistiques anonymisées (sans données personnelles brutes) pour Evidently."""
    try:
        os.makedirs(os.path.dirname(INFERENCE_LOG_PATH), exist_ok=True)
        s = batch_inputs["sensor"].squeeze(0).numpy()
        t = batch_inputs["trajectory"].squeeze(0).numpy()
        record = {
            "timestamp": time.time(),
            "sensor_vx_mean": float(s[:, 2].mean()) if "sensor" not in missing else None,
            "sensor_ax_mean": float(s[:, 4].mean()) if "sensor" not in missing else None,
            "sensor_yaw_mean": float(s[:, 6].mean()) if "sensor" not in missing else None,
            "traj_disp_m": float(np.linalg.norm(t[-1] - t[0])) if "trajectory" not in missing else None,
            "pred_final_disp_m": float(np.linalg.norm(pred[-1])),
            "missing_sensor": int("sensor" in missing),
            "missing_trajectory": int("trajectory" in missing),
            "latency_ms": round(latency_ms, 3),
        }
        with open(INFERENCE_LOG_PATH, "a") as f:
            f.write(json.dumps(record) + "\n")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    _ensure_loaded()
    return {
        "status": "ok",
        "model_loaded": bool(STATE.get("loaded")),
        "model_version": STATE.get("version"),
    }


@app.get("/model-info")
def model_info():
    _ensure_loaded()
    ref_metrics = {}
    if os.path.exists("reports/final_selection.json"):
        with open("reports/final_selection.json") as f:
            data = json.load(f)
            ref_metrics = data.get("comparison", {}).get("fusion", {})
    return {
        "model_name": MODEL_NAME,
        "alias": MODEL_ALIAS,
        "model_version": STATE.get("version"),
        "reference_metrics": ref_metrics,
        "model_card": "docs/model_card.md",
    }


@app.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    try:
        _ensure_loaded()
        batch = preprocess_sample(
            sensor=np.array(req.sensor, dtype=np.float32) if req.sensor is not None else None,
            trajectory=np.array(req.trajectory, dtype=np.float32) if req.trajectory is not None else None,
            mean=STATE["mean"],
            std=STATE["std"],
        )
        has_s = bool(batch["mask"]["sensor"])
        has_t = bool(batch["mask"]["trajectory"])
        used = [m for m, ok in [("sensor", has_s), ("trajectory", has_t)] if ok]
        missing = [m for m, ok in [("sensor", has_s), ("trajectory", has_t)] if not ok]

        for m in missing:
            MISSING_MOD_COUNT.labels(modality=m).inc()

        ts_model = STATE["ts_model"]
        with torch.no_grad():
            out = ts_model(
                batch["inputs"]["sensor"],
                batch["inputs"]["trajectory"],
                torch.tensor([has_s]),
                torch.tensor([has_t]),
            )
        pred_np = out.squeeze(0).numpy()

        # Heuristique de confiance basée sur la complétude des modalités (Tâche 5 robustesse)
        if has_s and has_t:
            confidence = 0.90
        elif has_s:
            confidence = 0.78
        else:
            confidence = 0.55

        elapsed_s = time.perf_counter() - t0
        latency_ms = elapsed_s * 1000.0
        REQ_LATENCY.observe(elapsed_s)
        REQ_COUNT.labels(status="success").inc()
        _log_inference_summary(batch["inputs"], missing, pred_np, latency_ms)

        return PredictResponse(
            prediction=np.round(pred_np, 4).tolist(),
            confidence=confidence,
            modalities_used=used,
            missing_modalities=missing,
            model_version=str(STATE["version"]),
            latency_ms=round(latency_ms, 3),
        )
    except Exception as exc:
        ERR_COUNT.inc()
        REQ_COUNT.labels(status="error").inc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/explain", response_model=ExplainResponse)
def explain(req: PredictRequest):
    _ensure_loaded()
    pt_model = STATE.get("pt_model")
    if pt_model is None:
        raise HTTPException(status_code=503, detail="Modèle PyTorch complet indisponible pour /explain.")

    batch = preprocess_sample(
        sensor=np.array(req.sensor, dtype=np.float32) if req.sensor is not None else None,
        trajectory=np.array(req.trajectory, dtype=np.float32) if req.trajectory is not None else None,
        mean=STATE["mean"],
        std=STATE["std"],
    )
    has_s = bool(batch["mask"]["sensor"])
    has_t = bool(batch["mask"]["trajectory"])
    used = [m for m, ok in [("sensor", has_s), ("trajectory", has_t)] if ok]

    # Contribution marginale des modalités (différence L2 par rapport à la baseline nulle)
    with torch.no_grad():
        p_00 = pt_model({"inputs": batch["inputs"], "mask": {"sensor": False, "trajectory": False}})
        p_10 = pt_model({"inputs": batch["inputs"], "mask": {"sensor": True, "trajectory": False}})
        p_01 = pt_model({"inputs": batch["inputs"], "mask": {"sensor": False, "trajectory": True}})
        p_11 = pt_model({"inputs": batch["inputs"], "mask": {"sensor": has_s, "trajectory": has_t}})

    phi_s = float(0.5 * (p_10 - p_00).norm().item() + 0.5 * (p_11 - p_01).norm().item()) if has_s else 0.0
    phi_t = float(0.5 * (p_01 - p_00).norm().item() + 0.5 * (p_11 - p_10).norm().item()) if has_t else 0.0

    ig_s, _ = integrated_gradients(pt_model, batch["inputs"], steps=10)
    chan_imp = ig_s.mean(dim=(0, 1)).detach().numpy()

    return ExplainResponse(
        modality_shapley={"sensor": round(phi_s, 4), "trajectory": round(phi_t, 4)},
        sensor_channel_importance={col: round(float(v), 4) for col, v in zip(SENSOR_COLS, chan_imp)},
        modalities_used=used,
        model_version=str(STATE["version"]),
    )
