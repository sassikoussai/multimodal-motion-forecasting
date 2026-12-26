"""
src/serving/preprocess.py
-------------------------
Prétraitement partagé pour l'inférence — garantit la cohérence exacte
avec `MultimodalDataset` (Tâche 4) et `src/preprocessing/utils.py` (Tâche 3).
"""

import json
import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch


def load_norm_stats(norm_path: str = "data/processed/norm.json") -> Tuple[torch.Tensor, torch.Tensor]:
    """Charge la moyenne et l'écart-type Z-score calculés sur le train set."""
    if not os.path.exists(norm_path):
        return torch.zeros(7, dtype=torch.float32), torch.ones(7, dtype=torch.float32)
    with open(norm_path) as f:
        stats = json.load(f)
    mean = torch.tensor(stats.get("mean", [0.0] * 7), dtype=torch.float32)
    std = torch.clamp(torch.tensor(stats.get("std", [1.0] * 7), dtype=torch.float32), min=1e-6)
    return mean, std


def preprocess_sample(
    sensor: Optional[np.ndarray],
    trajectory: Optional[np.ndarray],
    mean: torch.Tensor,
    std: torch.Tensor,
    hist_len: int = 20,
    n_sensor_features: int = 7,
) -> Dict[str, object]:
    """
    Transforme une entrée brute (sensor (20,7) et/ou trajectory (20,2))
    en tenseurs prêts pour le modèle, de manière identique à MultimodalDataset.__getitem__.
    """
    has_sensor = sensor is not None
    has_traj = trajectory is not None

    if has_sensor:
        s_arr = np.asarray(sensor, dtype=np.float32)
        if s_arr.shape != (hist_len, n_sensor_features):
            raise ValueError(f"sensor shape attendue ({hist_len}, {n_sensor_features}), reçue {s_arr.shape}")
        s_tensor = (torch.from_numpy(s_arr).clone() - mean) / std
    else:
        s_tensor = torch.zeros(hist_len, n_sensor_features, dtype=torch.float32)

    if has_traj:
        t_arr = np.asarray(trajectory, dtype=np.float32)
        if t_arr.shape != (hist_len, 2):
            raise ValueError(f"trajectory shape attendue ({hist_len}, 2), reçue {t_arr.shape}")
        t_tensor = torch.from_numpy(t_arr).clone()
    else:
        t_tensor = torch.zeros(hist_len, 2, dtype=torch.float32)

    return {
        "inputs": {
            "sensor": s_tensor.unsqueeze(0),       # (1, 20, 7)
            "trajectory": t_tensor.unsqueeze(0),   # (1, 20, 2)
        },
        "mask": {
            "sensor": has_sensor,
            "trajectory": has_traj,
        },
    }
