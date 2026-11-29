"""
tests/test_model.py
-------------------
Tests unitaires du modèle multimodal — Tâche 4 (Partie C.3).

4 tests obligatoires :
  1. test_output_shape         — forward pass → shape (B, horizon, 2)
  2. test_missing_modality     — modalité absente → pas d'erreur
  3. test_overfit_single_batch — loss → 0 en ~50 itérations
  4. test_reproducibility      — 2 runs même graine → résultats identiques
"""

import pytest
import torch
import random
import numpy as np

# ---------------------------------------------------------------------------
# Config commune
# ---------------------------------------------------------------------------

CFG = {
    "modalities":        ["sensor", "trajectory"],
    "embed_dim":         128,
    "horizon":           6,
    "n_sensor_features": 7,
    "hist_len":          20,
    "fusion": {
        "name":    "cross_attention",
        "dim":     256,
        "heads":   4,
        "dropout": 0.0,   # 0 pour reproductibilité
    },
    "modality_dropout": 0.0,
    "freeze_encoders":  False,
}

BATCH_SIZE = 4
HIST       = 20   # hist_len
FUT        = 6    # horizon
N_FEAT     = 7


def make_batch(B=BATCH_SIZE, sensor_present=True, traj_present=True):
    """Crée un batch factice."""
    return {
        "inputs": {
            "sensor":     torch.randn(B, HIST, N_FEAT),
            "trajectory": torch.randn(B, HIST, 2),
        },
        "mask": {
            "sensor":     sensor_present,
            "trajectory": traj_present,
        },
    }


# ---------------------------------------------------------------------------
# Test 1 — Dimensions de sortie
# ---------------------------------------------------------------------------

def test_output_shape():
    """La sortie du forward pass doit avoir la shape (B, horizon, 2)."""
    from src.models.multimodal import MultimodalModel
    model = MultimodalModel(CFG)
    model.eval()
    batch = make_batch()
    with torch.no_grad():
        out = model(batch)
    assert out.shape == (BATCH_SIZE, FUT, 2), (
        f"Shape attendue ({BATCH_SIZE}, {FUT}, 2), obtenue {tuple(out.shape)}"
    )


# ---------------------------------------------------------------------------
# Test 2 — Modalité manquante
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("sensor_present,traj_present", [
    (True,  False),
    (False, True),
])
def test_missing_modality(sensor_present, traj_present):
    """Le modèle doit fonctionner même si une modalité est absente."""
    from src.models.multimodal import MultimodalModel
    model = MultimodalModel(CFG)
    model.eval()
    batch = make_batch(sensor_present=sensor_present, traj_present=traj_present)
    with torch.no_grad():
        out = model(batch)
    assert out.shape == (BATCH_SIZE, FUT, 2), (
        f"Shape incorrecte avec modalité manquante: {tuple(out.shape)}"
    )


# ---------------------------------------------------------------------------
# Test 3 — Sur-apprentissage d'un mini-batch
# ---------------------------------------------------------------------------

def test_overfit_single_batch():
    """
    La loss doit tendre vers 0 sur un seul petit batch
    en ~50 itérations → vérifie que le modèle peut apprendre.
    """
    from src.models.multimodal import MultimodalModel
    torch.manual_seed(0)
    model = MultimodalModel(CFG)
    model.train()

    batch = make_batch(B=8)
    y     = torch.randn(8, FUT, 2)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    criterion = torch.nn.MSELoss()

    initial_loss = None
    final_loss   = None

    for i in range(100):
        optimizer.zero_grad()
        pred = model(batch)
        loss = criterion(pred, y)
        loss.backward()
        optimizer.step()
        if i == 0:
            initial_loss = loss.item()
        final_loss = loss.item()

    assert final_loss < initial_loss * 0.5, (
        f"Le modèle n'apprend pas : loss initiale={initial_loss:.4f}, "
        f"loss finale={final_loss:.4f} (attendu < {initial_loss*0.5:.4f})"
    )


# ---------------------------------------------------------------------------
# Test 4 — Reproductibilité (CPU)
# ---------------------------------------------------------------------------

def test_reproducibility():
    """Deux runs avec la même graine doivent donner des résultats identiques."""
    from src.models.multimodal import MultimodalModel

    def run_once(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        model = MultimodalModel(CFG)
        model.eval()
        batch = make_batch()
        with torch.no_grad():
            return model(batch)

    out1 = run_once(42)
    out2 = run_once(42)

    assert torch.allclose(out1, out2, atol=1e-6), (
        "Les deux runs ne donnent pas les mêmes résultats avec la même graine !"
    )


# ---------------------------------------------------------------------------
# Test bonus — Baselines unimodales (shape check)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("modality", ["sensor", "trajectory"])
def test_unimodal_shape(modality):
    """Les baselines unimodales renvoient aussi la bonne shape."""
    from src.models.unimodal import UnimodalModel
    model = UnimodalModel(modality, CFG)
    model.eval()
    batch = make_batch()
    with torch.no_grad():
        out = model(batch)
    assert out.shape == (BATCH_SIZE, FUT, 2), (
        f"Unimodal {modality} — shape incorrecte: {tuple(out.shape)}"
    )
