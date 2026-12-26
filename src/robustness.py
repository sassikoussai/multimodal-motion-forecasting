"""
src/robustness.py
-----------------
Tâche 5 — Partie D : Évaluation de la robustesse.

1. Modalités manquantes à l'inférence : taux d'absence 0%, 25%, 50%, 100%
   sur sensor et trajectory (comparé aux baselines unimodales).
2. Bruit additif croissant sur chaque modalité (sigma = 0.0, 0.05, 0.1, 0.2, 0.5, 1.0).
3. Incohérence entre modalités : association de sensor[i] avec trajectory[j != i].
4. Décalage de distribution (sous-groupes : véhicules quasi-stationnaires vs en mouvement).

Sorties :
  - reports/robustness_results.json
  - reports/plots/robustness.png

Usage :
  python -m src.robustness
"""

import json
import os
import time
from copy import deepcopy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from src.ablation import load_best_fusion_cfg
from src.data.dataset import make_dataloader
from src.optimize import build_model_from_trial_cfg, build_optimizer
from src.train import compute_metrics, run_epoch, set_seed


def train_reference_model(model_name: str, cfg: dict, lr_fus: float, seed: int = 42, processed_dir: str = "data/processed"):
    """Entraîne un modèle de référence avec la meilleure config pour les tests de robustesse."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bs = cfg["train"]["batch_size"]
    lr_enc = float(cfg["train"]["lr"])
    wd = float(cfg["train"]["weight_decay"])

    train_loader = make_dataloader(processed_dir, "train", bs, 0, augment=True)
    val_loader = make_dataloader(processed_dir, "val", bs, 0, augment=False)

    model = build_model_from_trial_cfg(model_name, cfg).to(device)
    optimizer = build_optimizer(model_name, model, lr_enc, lr_fus, wd)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    criterion = nn.MSELoss()

    best_v, best_st, no_i = float("inf"), None, 0
    for _ in range(50):
        run_epoch(model, train_loader, optimizer, criterion, device, train=True)
        vl = run_epoch(model, val_loader, optimizer, criterion, device, train=False)
        scheduler.step(vl["loss"])
        if vl["loss"] < best_v:
            best_v = vl["loss"]
            best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_i = 0
        else:
            no_i += 1
            if no_i >= 10:
                break
    if best_st is not None:
        model.load_state_dict(best_st)
    model.eval()
    return model, device


def eval_missing_rate(model, test_loader, device, target_modality: str, drop_rate: float, seed: int = 42) -> float:
    """Évalue l'ADE lorsque `target_modality` est absente avec probabilité `drop_rate`."""
    rng = np.random.default_rng(seed)
    all_p, all_y = [], []
    with torch.no_grad():
        for batch in test_loader:
            inputs = {m: t.clone().to(device) for m, t in batch["inputs"].items()}
            mask = {m: v.clone() for m, v in batch["mask"].items()}
            y = batch["y"].to(device)

            # Appliquer le masquage échantillon par échantillon
            bs = y.size(0)
            preds_list = []
            for i in range(bs):
                drop = rng.random() < drop_rate
                s_in = inputs["sensor"][i : i + 1]
                t_in = inputs["trajectory"][i : i + 1]
                m_i = {
                    "sensor": False if (target_modality == "sensor" and drop) else True,
                    "trajectory": False if (target_modality == "trajectory" and drop) else True,
                }
                p_i = model({"inputs": {"sensor": s_in, "trajectory": t_in}, "mask": m_i})
                preds_list.append(p_i)
            pred = torch.cat(preds_list, dim=0)
            h = min(pred.shape[1], y.shape[1])
            all_p.append(pred[:, :h].cpu())
            all_y.append(y[:, :h].cpu())
    return compute_metrics(torch.cat(all_p), torch.cat(all_y))["ade"]


def eval_noise(model, test_loader, device, target_modality: str, sigma: float, seed: int = 42) -> float:
    """Évalue l'ADE avec bruit gaussien additif N(0, sigma) sur `target_modality`."""
    torch.manual_seed(seed)
    all_p, all_y = [], []
    with torch.no_grad():
        for batch in test_loader:
            inputs = {m: t.clone().to(device) for m, t in batch["inputs"].items()}
            if sigma > 0:
                inputs[target_modality] = inputs[target_modality] + torch.randn_like(inputs[target_modality]) * sigma
            y = batch["y"].to(device)
            pred = model({"inputs": inputs, "mask": batch["mask"]})
            h = min(pred.shape[1], y.shape[1])
            all_p.append(pred[:, :h].cpu())
            all_y.append(y[:, :h].cpu())
    return compute_metrics(torch.cat(all_p), torch.cat(all_y))["ade"]


def eval_modality_mismatch(model, test_loader, device) -> dict:
    """Associe sensor[i] avec trajectory[(i+1) % N] pour tester la cohérence inter-modale."""
    all_p_clean, all_p_mix, all_y_s, all_y_t = [], [], [], []
    with torch.no_grad():
        for batch in test_loader:
            inputs = {m: t.to(device) for m, t in batch["inputs"].items()}
            y = batch["y"].to(device)
            p_clean = model({"inputs": inputs, "mask": batch["mask"]})

            # Décalage circulaire sur la modalité trajectory
            perm = torch.roll(torch.arange(y.size(0)), shifts=1)
            mix_inputs = {
                "sensor": inputs["sensor"],
                "trajectory": inputs["trajectory"][perm],
            }
            p_mix = model({"inputs": mix_inputs, "mask": batch["mask"]})

            h = min(p_clean.shape[1], y.shape[1])
            all_p_clean.append(p_clean[:, :h].cpu())
            all_p_mix.append(p_mix[:, :h].cpu())
            all_y_s.append(y[:, :h].cpu())
            all_y_t.append(y[perm][:, :h].cpu())

    p_clean = torch.cat(all_p_clean)
    p_mix = torch.cat(all_p_mix)
    y_sensor = torch.cat(all_y_s)
    y_traj = torch.cat(all_y_t)

    return {
        "ade_clean": compute_metrics(p_clean, y_sensor)["ade"],
        "ade_mismatch_vs_sensor_target": compute_metrics(p_mix, y_sensor)["ade"],
        "ade_mismatch_vs_traj_target": compute_metrics(p_mix, y_traj)["ade"],
        "mean_pred_shift_m": float((p_mix - p_clean).norm(dim=-1).mean().item()),
    }


def eval_distribution_shift(model, test_loader, device) -> dict:
    """Compare la performance sur véhicules quasi-stationnaires (<0.5m) vs en mouvement."""
    all_p, all_y = [], []
    with torch.no_grad():
        for batch in test_loader:
            inputs = {m: t.to(device) for m, t in batch["inputs"].items()}
            y = batch["y"].to(device)
            pred = model({"inputs": inputs, "mask": batch["mask"]})
            h = min(pred.shape[1], y.shape[1])
            all_p.append(pred[:, :h].cpu())
            all_y.append(y[:, :h].cpu())
    preds, targets = torch.cat(all_p), torch.cat(all_y)
    disp = targets[:, -1, :].norm(dim=-1)
    ade_per_sample = (preds - targets).norm(dim=-1).mean(dim=-1)

    stat_mask = disp < 0.5
    mov_mask = ~stat_mask
    return {
        "quasi_stationary_count": int(stat_mask.sum().item()),
        "quasi_stationary_ade": float(ade_per_sample[stat_mask].mean().item()) if stat_mask.any() else None,
        "moving_count": int(mov_mask.sum().item()),
        "moving_ade": float(ade_per_sample[mov_mask].mean().item()) if mov_mask.any() else None,
    }


def main():
    t0 = time.time()
    cfg, lr_fus = load_best_fusion_cfg()
    os.makedirs("reports/plots", exist_ok=True)
    test_loader = make_dataloader("data/processed", "test", 64, 0, augment=False)

    print("=== Entraînement des modèles pour les tests de robustesse ===")
    fusion_model, device = train_reference_model("fusion", cfg, lr_fus)
    uni_sensor, _ = train_reference_model("unimodal_sensor", cfg, lr_fus)
    uni_traj, _ = train_reference_model("unimodal_traj", cfg, lr_fus)

    # Baselines unimodales (référence constante)
    uni_s_ade = eval_noise(uni_sensor, test_loader, device, "sensor", 0.0)
    uni_t_ade = eval_noise(uni_traj, test_loader, device, "trajectory", 0.0)

    # 1. Modalités manquantes
    rates = [0.0, 0.25, 0.5, 1.0]
    miss_sensor = {str(r): eval_missing_rate(fusion_model, test_loader, device, "sensor", r) for r in rates}
    miss_traj = {str(r): eval_missing_rate(fusion_model, test_loader, device, "trajectory", r) for r in rates}

    # 2. Bruit additif
    sigmas = [0.0, 0.05, 0.1, 0.2, 0.5, 1.0]
    noise_sensor = {str(s): eval_noise(fusion_model, test_loader, device, "sensor", s) for s in sigmas}
    noise_traj = {str(s): eval_noise(fusion_model, test_loader, device, "trajectory", s) for s in sigmas}

    # 3. Incohérence entre modalités
    mismatch = eval_modality_mismatch(fusion_model, test_loader, device)

    # 4. Décalage de distribution (régimes)
    dist_shift = eval_distribution_shift(fusion_model, test_loader, device)

    # Graphiques
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot([r * 100 for r in rates], [miss_sensor[str(r)] for r in rates], "o-", label="Fusion (sensor manquant)")
    axes[0].plot([r * 100 for r in rates], [miss_traj[str(r)] for r in rates], "s-", label="Fusion (trajectory manquante)")
    axes[0].axhline(uni_s_ade, color="tab:green", linestyle="--", label=f"Unimodal sensor ({uni_s_ade:.2f}m)")
    axes[0].axhline(uni_t_ade, color="tab:red", linestyle="--", label=f"Unimodal traj ({uni_t_ade:.2f}m)")
    axes[0].set_title("Robustesse aux modalités manquantes")
    axes[0].set_xlabel("Taux d'absence (%)")
    axes[0].set_ylabel("ADE Test (m)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(sigmas, [noise_sensor[str(s)] for s in sigmas], "o-", label="Bruit sur sensor")
    axes[1].plot(sigmas, [noise_traj[str(s)] for s in sigmas], "s-", label="Bruit sur trajectory")
    axes[1].set_title("Robustesse au bruit gaussien additif")
    axes[1].set_xlabel("Écart-type du bruit (σ)")
    axes[1].set_ylabel("ADE Test (m)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("reports/plots/robustness.png", dpi=150)
    plt.close(fig)

    out = {
        "elapsed_s": round(time.time() - t0, 2),
        "unimodal_baselines_ade": {"sensor": uni_s_ade, "trajectory": uni_t_ade},
        "missing_modality_ade": {"drop_sensor": miss_sensor, "drop_trajectory": miss_traj},
        "noise_ade": {"noise_sensor": noise_sensor, "noise_trajectory": noise_traj},
        "modality_mismatch": mismatch,
        "distribution_shift": dist_shift,
    }
    with open("reports/robustness_results.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== Résultats Robustesse ===")
    print("Missing sensor    :", miss_sensor)
    print("Missing trajectory:", miss_traj)
    print("Noise sensor      :", noise_sensor)
    print("Noise trajectory  :", noise_traj)
    print("Mismatch          :", mismatch)
    print("Distribution shift:", dist_shift)
    print("✅ Sauvegardé : reports/robustness_results.json et reports/plots/robustness.png")
    return out


if __name__ == "__main__":
    main()
