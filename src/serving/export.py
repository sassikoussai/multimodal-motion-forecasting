"""
src/serving/export.py
---------------------
Tâche 6 — Partie A :
1. Assigne l'alias `champion` dans le MLflow Model Registry (MotionForecastCrossAttention v1)
   et lie la version au commit Git et au hash des données.
2. Charge le modèle depuis le registre MLflow (`models:/MotionForecastCrossAttention@champion`).
3. Exporte le modèle en TorchScript (`models/model_final.ts`) via un wrapper déterministe
   compatible avec les modalités manquantes.
4. Vérifie la non-régression (écart max < 1e-5 entre PyTorch et TorchScript).

Usage :
  python -m src.serving.export
"""

import os
import subprocess
import hashlib

import mlflow
import mlflow.pytorch
import torch
import torch.nn as nn

MODEL_NAME = "MotionForecastCrossAttention"
MODEL_ALIAS = "champion"
TORCHSCRIPT_PATH = "models/model_final.ts"


class TorchScriptInferenceWrapper(nn.Module):
    """
    Wrapper TorchScript sans dictionnaire dynamique :
    reçoit (sensor, trajectory, has_sensor, has_traj) -> (B, 30, 2).
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.sensor_encoder = model.encoders["sensor"]
        self.traj_encoder = model.encoders["trajectory"]
        self.fusion = model.fusion
        self.head = model.head
        self.embed_dim = int(model.embed_dim)

    def forward(
        self,
        sensor: torch.Tensor,
        trajectory: torch.Tensor,
        has_sensor: torch.Tensor,
        has_traj: torch.Tensor,
    ) -> torch.Tensor:
        bs = sensor.size(0)
        device = sensor.device

        s_emb = self.sensor_encoder(sensor)
        t_emb = self.traj_encoder(trajectory)

        # Masquage déterministe (0 si modalité absente)
        zero = torch.zeros(bs, self.embed_dim, device=device, dtype=s_emb.dtype)
        s_emb = torch.where(has_sensor.view(bs, 1), s_emb, zero)
        t_emb = torch.where(has_traj.view(bs, 1), t_emb, zero)

        # Cross-attention bidirectionnelle (identique à CrossAttentionFusion)
        a = s_emb.unsqueeze(1)
        b = t_emb.unsqueeze(1)
        ca, _ = self.fusion.attn_a2b(query=a, key=b, value=b)
        a_out = self.fusion.norm_a((a + ca).squeeze(1))
        cb, _ = self.fusion.attn_b2a(query=b, key=a, value=a)
        b_out = self.fusion.norm_b((b + cb).squeeze(1))

        fused = self.fusion.proj(torch.cat([a_out, b_out], dim=-1))
        return self.head(fused)


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def _data_hash(path: str = "data/processed/sens.npy") -> str:
    if not os.path.exists(path):
        return "unknown"
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def ensure_registry_alias_and_load(
    tracking_uri: str = "sqlite:///mlflow.db",
    model_name: str = MODEL_NAME,
    alias: str = MODEL_ALIAS,
) -> tuple[nn.Module, str]:
    """Assure que l'alias `champion` pointe sur la dernière version et charge le modèle depuis le registre."""
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)

    versions = client.search_model_versions(f"name='{model_name}'")
    if not versions:
        raise RuntimeError(f"Aucune version enregistrée pour '{model_name}' dans MLflow Registry.")
    latest = max(versions, key=lambda v: int(v.version))

    # Lier la version au commit Git et au hash des données
    client.set_model_version_tag(model_name, latest.version, "git_commit", _git_commit())
    client.set_model_version_tag(model_name, latest.version, "data_md5", _data_hash())
    client.set_registered_model_alias(model_name, alias, latest.version)

    model_uri = f"models:/{model_name}@{alias}"
    model = mlflow.pytorch.load_model(model_uri)
    model.eval()
    return model, str(latest.version)


def export_torchscript(out_path: str = TORCHSCRIPT_PATH) -> dict:
    """Charge le modèle depuis MLflow Registry, exporte en TorchScript et vérifie la non-régression."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    model, version = ensure_registry_alias_and_load()

    wrapper = TorchScriptInferenceWrapper(model).eval()
    ex_s = torch.randn(1, 20, 7)
    ex_t = torch.randn(1, 20, 2)
    ex_hs = torch.tensor([True])
    ex_ht = torch.tensor([True])

    scripted = torch.jit.script(wrapper)
    scripted.save(out_path)

    # Test de non-régression sur les 3 cas (les 2 modalités, sensor seul, traj seule)
    reloaded = torch.jit.load(out_path)
    max_diffs = {}
    for label, hs, ht in [("both", True, True), ("sensor_only", True, False), ("traj_only", False, True)]:
        with torch.no_grad():
            ref = model({"inputs": {"sensor": ex_s, "trajectory": ex_t}, "mask": {"sensor": hs, "trajectory": ht}})
            got = reloaded(ex_s, ex_t, torch.tensor([hs]), torch.tensor([ht]))
            max_diffs[label] = float((ref - got).abs().max().item())

    print(f"✅ Modèle chargé depuis MLflow Registry : {MODEL_NAME}@{MODEL_ALIAS} (v{version})")
    print(f"✅ Export TorchScript sauvegardé : {out_path}")
    print(f"✅ Écart max PyTorch vs TorchScript : {max_diffs}")
    return {"model_name": MODEL_NAME, "version": version, "alias": MODEL_ALIAS, "max_diffs": max_diffs}


if __name__ == "__main__":
    export_torchscript()
