"""
tests/test_packaging.py
-----------------------
Tests de la Partie A (Tâche 6) :
  1. Non-régression de l'export TorchScript vs modèle PyTorch d'origine.
  2. Cohérence exacte entre le prétraitement d'entraînement (MultimodalDataset)
     et le prétraitement d'inférence (preprocess_sample).
"""

import os
import numpy as np
import pytest
import torch

from src.data.dataset import MultimodalDataset
from src.models.multimodal import MultimodalModel
from src.serving.export import TorchScriptInferenceWrapper
from src.serving.preprocess import load_norm_stats, preprocess_sample


def test_torchscript_non_regression(tmp_path):
    """L'export TorchScript doit produire exactement les mêmes sorties que le modèle PyTorch."""
    cfg = {
        "modalities": ["sensor", "trajectory"],
        "embed_dim": 64,
        "horizon": 30,
        "n_sensor_features": 7,
        "hist_len": 20,
        "fusion": {"name": "cross_attention", "dim": 128, "heads": 2, "dropout": 0.05},
        "modality_dropout": 0.0,
    }
    model = MultimodalModel(cfg).eval()
    wrapper = TorchScriptInferenceWrapper(model).eval()
    ts_path = tmp_path / "model.ts"
    torch.jit.script(wrapper).save(str(ts_path))
    reloaded = torch.jit.load(str(ts_path))

    s = torch.randn(2, 20, 7)
    t = torch.randn(2, 20, 2)

    for hs, ht in [(True, True), (True, False), (False, True)]:
        with torch.no_grad():
            ref = model({"inputs": {"sensor": s, "trajectory": t}, "mask": {"sensor": hs, "trajectory": ht}})
            got = reloaded(s, t, torch.tensor([hs, hs]), torch.tensor([ht, ht]))
        assert torch.allclose(ref, got, atol=1e-5), f"Écart TorchScript trop grand pour ({hs}, {ht})"


def test_train_inference_preprocessing_consistency():
    """Le même exemple brut doit produire exactement le même tenseur en train (sans aug) et à l'inférence."""
    if not os.path.exists("data/processed/sens.npy"):
        pytest.skip("data/processed non disponible")

    ds = MultimodalDataset("data/processed", split="test", augment=False, norm=True)
    raw_sens = ds.sens[0].numpy()         # (20, 7) brut avant normalisation
    raw_traj = ds.sens[0, :, :2].numpy()  # (20, 2)

    from_ds = ds[0]
    mean, std = load_norm_stats("data/processed/norm.json")
    from_inf = preprocess_sample(raw_sens, raw_traj, mean, std)

    assert torch.allclose(from_ds["inputs"]["sensor"], from_inf["inputs"]["sensor"].squeeze(0), atol=1e-6)
    assert torch.allclose(from_ds["inputs"]["trajectory"], from_inf["inputs"]["trajectory"].squeeze(0), atol=1e-6)
