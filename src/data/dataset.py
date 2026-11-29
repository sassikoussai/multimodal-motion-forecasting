"""
src/data/dataset.py
-------------------
MultimodalDataset — PyTorch Dataset pour le projet NuScenes multimodal.

Structure des fichiers attendus (produits par le pipeline DVC) :
  data/processed/sens.npy        (N, HIST, 7)   séries temporelles capteurs
  data/processed/fut.npy         (N, FUT, 2)    trajectoires futures (cible)
  data/processed/train_mask.npy  (N,)           True = train, False = val/test
  data/processed/norm.json       stats de normalisation {mean, std}

Modalités :
  - 'sensor'     : série temporelle (hist_len, 7) = [rel_x, rel_y, vx, vy, ax, ay, yaw_rate]
  - 'trajectory' : positions passées xy seulement (hist_len, 2) = sens[:, :2]
"""

import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, Any, Optional, List


# ---------------------------------------------------------------------------
# Augmentations (train only)
# ---------------------------------------------------------------------------

def _jitter(x: torch.Tensor, sigma: float = 0.01) -> torch.Tensor:
    """Ajoute un bruit gaussien léger sur les séries temporelles."""
    return x + torch.randn_like(x) * sigma


def _scale(x: torch.Tensor, low: float = 0.9, high: float = 1.1) -> torch.Tensor:
    """Mise à l'échelle aléatoire des amplitudes."""
    factor = torch.empty(1).uniform_(low, high)
    return x * factor


def sensor_augment(x: torch.Tensor) -> torch.Tensor:
    """Augmentation propre à la modalité capteur (train only)."""
    x = _jitter(x, sigma=0.005)
    x = _scale(x, 0.95, 1.05)
    return x


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class MultimodalDataset(Dataset):
    """
    Dataset multimodal NuScenes.

    Args:
        processed_dir : chemin vers data/processed/
        split         : 'train', 'val' ou 'test'
        augment       : active les augmentations (train only)
        norm          : applique la normalisation Z-score sur la modalité sensor
    """

    SPLITS = ("train", "val", "test")

    def __init__(
        self,
        processed_dir: str = "data/processed",
        split: str = "train",
        augment: bool = False,
        norm: bool = True,
    ):
        assert split in self.SPLITS, f"split doit être dans {self.SPLITS}"
        self.split = split
        self.augment = augment and (split == "train")

        # --- Chargement des tableaux ---
        sens_path  = os.path.join(processed_dir, "sens.npy")
        fut_path   = os.path.join(processed_dir, "fut.npy")
        mask_path  = os.path.join(processed_dir, "train_mask.npy")
        norm_path  = os.path.join(processed_dir, "norm.json")

        for p in [sens_path, fut_path, mask_path]:
            if not os.path.exists(p):
                raise FileNotFoundError(
                    f"{p} introuvable. Lancez d'abord : dvc repro"
                )

        sens_all  = np.load(sens_path).astype(np.float32)   # (N, H, 7)
        fut_all   = np.load(fut_path).astype(np.float32)    # (N, F, 2)
        mask_all  = np.load(mask_path)                       # (N,) bool

        # --- Découpage train / val / test ---
        # Convention : train_mask == True  → train
        #              train_mask == False → val (80 %) + test (20 %)
        train_idx = np.where(mask_all)[0]
        other_idx = np.where(~mask_all)[0]
        rng = np.random.default_rng(42)
        rng.shuffle(other_idx)
        split_pt  = int(len(other_idx) * 0.8)
        val_idx   = other_idx[:split_pt]
        test_idx  = other_idx[split_pt:]

        idx_map = {"train": train_idx, "val": val_idx, "test": test_idx}
        idx = idx_map[split]

        self.sens = torch.from_numpy(sens_all[idx])   # (n, H, 7)
        self.fut  = torch.from_numpy(fut_all[idx])    # (n, F, 2)

        # --- Normalisation Z-score (calculée sur train uniquement) ---
        self.norm = norm
        if norm and os.path.exists(norm_path):
            with open(norm_path) as f:
                stats = json.load(f)
            # norm.json produit par windowing : {"mean": [...], "std": [...]}
            mean = torch.tensor(stats.get("mean", [0.0] * 7), dtype=torch.float32)
            std  = torch.tensor(stats.get("std",  [1.0] * 7), dtype=torch.float32)
            std  = torch.clamp(std, min=1e-6)
            self.mean = mean  # (7,)
            self.std  = std   # (7,)
        else:
            self.mean = torch.zeros(7)
            self.std  = torch.ones(7)

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.sens)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        sensor = self.sens[i].clone()          # (H, 7)
        traj   = self.sens[i, :, :2].clone()  # (H, 2)  — positions xy passées
        y      = self.fut[i].clone()           # (F, 2)

        # Normalisation
        if self.norm:
            sensor = (sensor - self.mean) / self.std

        # Augmentations (train only)
        if self.augment:
            sensor = sensor_augment(sensor)
            # NOTE : on n'augmente PAS traj indépendamment → cohérence entre modalités

        return {
            "inputs": {
                "sensor":     sensor,   # (H, 7)
                "trajectory": traj,     # (H, 2)
            },
            "mask": {
                "sensor":     True,
                "trajectory": True,
            },
            "y": y,  # (F, 2)
        }


# ---------------------------------------------------------------------------
# Collate function (gère modalités absentes / tailles variables)
# ---------------------------------------------------------------------------

def multimodal_collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Empile un batch d'échantillons.
    Gère les modalités absentes (None → tensor de zéros de même shape).
    """
    # Collecter toutes les modalités présentes dans au moins un sample
    modalities = list(batch[0]["inputs"].keys())

    inputs_batch: Dict[str, torch.Tensor] = {}
    mask_batch:   Dict[str, torch.Tensor] = {}

    for m in modalities:
        tensors = []
        masks   = []
        for sample in batch:
            x = sample["inputs"].get(m)
            present = sample["mask"].get(m, False) and x is not None
            if present:
                tensors.append(x)
            else:
                # Jeton zéro de même shape que le premier sample valide
                ref = next(
                    (s["inputs"][m] for s in batch if s["inputs"].get(m) is not None),
                    torch.zeros(1)
                )
                tensors.append(torch.zeros_like(ref))
            masks.append(present)

        inputs_batch[m] = torch.stack(tensors)          # (B, ...)
        mask_batch[m]   = torch.tensor(masks)           # (B,) bool

    y_batch = torch.stack([s["y"] for s in batch])     # (B, F, 2)

    return {"inputs": inputs_batch, "mask": mask_batch, "y": y_batch}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_dataloader(
    processed_dir: str = "data/processed",
    split: str = "train",
    batch_size: int = 64,
    num_workers: int = 0,
    augment: bool = True,
    norm: bool = True,
) -> DataLoader:
    """Crée un DataLoader prêt à l'emploi."""
    ds = MultimodalDataset(
        processed_dir=processed_dir,
        split=split,
        augment=augment and (split == "train"),
        norm=norm,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        collate_fn=multimodal_collate,
        pin_memory=False,
    )
