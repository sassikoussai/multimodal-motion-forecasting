"""
MultimodalModel — Assemble encodeurs + fusion + tête à partir de la config.

Usage :
    from src.models.multimodal import MultimodalModel
    model = MultimodalModel(cfg)
    out = model(batch)   # (B, horizon, 2)
"""
import torch
import torch.nn as nn
from typing import Dict, Any

from .encoders.sensor_encoder import SensorEncoder
from .encoders.traj_encoder import TrajEncoder
from .fusion.concat import ConcatFusion
from .fusion.cross_attention import CrossAttentionFusion
from .heads.regression_head import RegressionHead

FUSION_REGISTRY = {
    "concat": ConcatFusion,
    "cross_attention": CrossAttentionFusion,
}


class MultimodalModel(nn.Module):
    """Modèle multimodal configurable."""

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__()
        self.modalities = cfg.get("modalities", ["sensor", "trajectory"])
        self.embed_dim = cfg.get("embed_dim", 128)
        embed_dim = cfg.get("embed_dim", 128)
        fusion_cfg = cfg.get("fusion", {"name": "cross_attention", "dim": 256,
                                         "heads": 4, "dropout": 0.1})
        horizon = cfg.get("horizon", 6)
        self.modality_dropout = cfg.get("modality_dropout", 0.0)

        # Encodeurs
        self.encoders = nn.ModuleDict({
            "sensor": SensorEncoder(
                n_features=cfg.get("n_sensor_features", 11),
                embed_dim=embed_dim,
            ),
            "trajectory": TrajEncoder(
                hist_len=cfg.get("hist_len", 4),
                embed_dim=embed_dim,
            ),
        })

        # Gel des encodeurs si demandé
        if cfg.get("freeze_encoders", False):
            for enc in self.encoders.values():
                for p in enc.parameters():
                    p.requires_grad = False

        # Module de fusion
        fusion_name = fusion_cfg.get("name", "cross_attention")
        fusion_cls = FUSION_REGISTRY[fusion_name]
        out_dim = fusion_cfg.get("dim", 256)
        if fusion_name == "cross_attention":
            self.fusion = fusion_cls(
                embed_dim=embed_dim,
                num_heads=fusion_cfg.get("heads", 4),
                dropout=fusion_cfg.get("dropout", 0.1),
                out_dim=out_dim,
            )
        else:
            self.fusion = fusion_cls(
                embed_dim=embed_dim,
                n_modalities=len(self.modalities),
                out_dim=out_dim,
            )

        # Tête de régression
        self.head = RegressionHead(in_dim=out_dim, horizon=horizon)

    def forward(self, batch: Dict[str, Any]) -> torch.Tensor:
        inputs = batch["inputs"]
        mask = batch["mask"]

        # Modality dropout à l'entraînement
        if self.training and self.modality_dropout > 0:
            import random
            for m in self.modalities:
                if random.random() < self.modality_dropout:
                    mask = {**mask, m: False}

        # Encodage
        embeddings = {}
        B = next(iter(inputs.values())).size(0)
        for m in self.modalities:
            m_present = mask.get(m, False)
            # mask peut être un bool Python ou un tenseur booléen (batch)
            if isinstance(m_present, torch.Tensor):
                m_present = bool(m_present.all().item())
            if m_present and inputs.get(m) is not None:
                embeddings[m] = self.encoders[m](inputs[m])
            else:
                # Jeton zéro de dimension embed_dim pour modalité absente
                ref = next(iter(self.encoders[m].parameters()))
                embeddings[m] = torch.zeros(B, self.embed_dim, device=ref.device)

        # Fusion
        fused = self.fusion(embeddings, mask)

        # Prédiction
        return self.head(fused)
