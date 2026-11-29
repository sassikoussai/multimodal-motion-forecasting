"""
Tête de régression pour prédire la trajectoire future.
Entrée : (B, fused_dim)
Sortie : (B, horizon, 2)  — coordonnées (x, y) futures
"""
import torch
import torch.nn as nn


class RegressionHead(nn.Module):
    """MLP → prédiction de trajectoire."""

    def __init__(self, in_dim: int = 256, horizon: int = 6, dropout: float = 0.1):
        super().__init__()
        self.horizon = horizon
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, horizon * 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(x.size(0), self.horizon, 2)
