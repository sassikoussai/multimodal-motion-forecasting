"""
src/models/unimodal.py
----------------------
Modèle unimodal : un seul encodeur + tête de régression.
Utilisé pour les baselines de la Tâche 4 (Partie B).
"""
import torch
import torch.nn as nn
from typing import Dict, Any

from .encoders.sensor_encoder import SensorEncoder
from .encoders.traj_encoder import TrajEncoder
from .heads.regression_head import RegressionHead

ENCODER_REGISTRY = {
    "sensor":     SensorEncoder,
    "trajectory": TrajEncoder,
}


class UnimodalModel(nn.Module):
    """
    Baseline unimodale : un seul encodeur → tête de régression.

    Args:
        modality : 'sensor' ou 'trajectory'
        cfg      : dict de configuration (embed_dim, horizon, ...)
    """

    def __init__(self, modality: str, cfg: Dict[str, Any]):
        super().__init__()
        assert modality in ENCODER_REGISTRY, \
            f"modality doit être dans {list(ENCODER_REGISTRY)}"
        self.modality = modality
        embed_dim = cfg.get("embed_dim", 128)
        horizon   = cfg.get("horizon", 6)

        if modality == "sensor":
            self.encoder = SensorEncoder(
                n_features=cfg.get("n_sensor_features", 7),
                embed_dim=embed_dim,
            )
        else:
            self.encoder = TrajEncoder(
                hist_len=cfg.get("hist_len", 20),
                embed_dim=embed_dim,
            )

        self.head = RegressionHead(in_dim=embed_dim, horizon=horizon)

    def forward(self, batch: Dict[str, Any]) -> torch.Tensor:
        x = batch["inputs"][self.modality]
        z = self.encoder(x)
        return self.head(z)
