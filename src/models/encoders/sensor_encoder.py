"""
Sensor Encoder — CNN 1D sur les séries temporelles multimodales NuScenes.
Entrée : (batch, seq_len, n_features)
Sortie : (batch, embed_dim)
"""
import torch
import torch.nn as nn


class SensorEncoder(nn.Module):
    """CNN 1D pour encoder les séries temporelles capteurs."""

    def __init__(self, n_features: int, embed_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            # (B, n_features, T)
            nn.Conv1d(n_features, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),   # (B, 128, 1)
            nn.Flatten(),              # (B, 128)
            nn.Linear(128, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C) → permute → (B, C, T)
        return self.net(x.permute(0, 2, 1))
