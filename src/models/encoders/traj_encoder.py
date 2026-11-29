"""
Trajectory Encoder — MLP sur les coordonnées passées (x, y) de l'agent.
Entrée : (batch, hist_len * 2)  — coordonnées aplatties
Sortie : (batch, embed_dim)
"""
import torch
import torch.nn as nn


class TrajEncoder(nn.Module):
    """MLP pour encoder la trajectoire historique."""

    def __init__(self, hist_len: int = 4, embed_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        in_dim = hist_len * 2  # (x, y) × hist_len
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Linear(64, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, hist_len, 2) → flatten → (B, hist_len*2)
        return self.net(x.flatten(1))
