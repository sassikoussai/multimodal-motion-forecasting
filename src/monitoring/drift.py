"""
src/monitoring/drift.py
-----------------------
Tâche 6 — Partie D.2 & D.3 :
Surveillance du modèle, simulation d'une dérive progressive et déclenchement d'alerte.

1. Calcule les distributions de référence sur l'ensemble d'entraînement (`sens.npy`).
2. Simule un flux de production en 4 phases avec dérive progressive sur `sensor`
   (décalage d'échelle/bruit croissant + taux croissant de modalités manquantes).
3. Calcule les tests de dérive par modalité (Kolmogorov-Smirnov p-value & distance de Wasserstein),
   le taux de modalités manquantes et la dérive des prédictions.
4. Déclenche une alerte si `ks_p_value < 0.05` sur >= 2 canaux ou `missing_rate > 0.25`.

Sorties :
  - reports/drift_report.json
  - reports/plots/drift_monitoring.png

Usage :
  python -m src.monitoring.drift
"""

import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import ks_2samp, wasserstein_distance

from src.serving.export import TORCHSCRIPT_PATH, export_torchscript
from src.serving.preprocess import load_norm_stats

SENSOR_COLS = ["rel_x", "rel_y", "vx", "vy", "ax", "ay", "yaw_rate"]
KS_P_THRESHOLD = 0.05
MISSING_RATE_THRESHOLD = 0.25


def summarize_features(sens: np.ndarray) -> dict:
    """Extrait les résumés par échantillon pour la surveillance de dérive."""
    return {
        "vx_mean": sens[:, :, 2].mean(axis=1),
        "ax_mean": sens[:, :, 4].mean(axis=1),
        "yaw_mean": sens[:, :, 6].mean(axis=1),
        "traj_disp": np.linalg.norm(sens[:, -1, :2] - sens[:, 0, :2], axis=1),
    }


def run_drift_simulation() -> dict:
    os.makedirs("reports/plots", exist_ok=True)
    if not os.path.exists(TORCHSCRIPT_PATH):
        export_torchscript(TORCHSCRIPT_PATH)
    ts_model = torch.jit.load(TORCHSCRIPT_PATH).eval()
    mean, std = load_norm_stats("data/processed/norm.json")

    sens_all = np.load("data/processed/sens.npy").astype(np.float32)
    mask_all = np.load("data/processed/train_mask.npy")
    ref_sens = sens_all[mask_all]
    prod_base = sens_all[~mask_all]
    ref_feats = summarize_features(ref_sens)

    rng = np.random.default_rng(42)
    phases = [
        {"name": "Phase 1 (Nominal)", "drift_sigma": 0.0, "bias_vx": 0.0, "miss_rate": 0.05},
        {"name": "Phase 2 (Dérive légère)", "drift_sigma": 0.3, "bias_vx": 0.8, "miss_rate": 0.15},
        {"name": "Phase 3 (Dérive modérée)", "drift_sigma": 0.8, "bias_vx": 2.0, "miss_rate": 0.30},
        {"name": "Phase 4 (Dérive sévère)", "drift_sigma": 1.5, "bias_vx": 4.0, "miss_rate": 0.45},
    ]

    # Prédictions de référence
    with torch.no_grad():
        ref_norm = (torch.from_numpy(ref_sens) - mean) / std
        ref_traj = torch.from_numpy(ref_sens[:, :, :2])
        ref_pred = ts_model(ref_norm, ref_traj, torch.ones(len(ref_sens), dtype=torch.bool), torch.ones(len(ref_sens), dtype=torch.bool))
        ref_pred_disp = ref_pred[:, -1, :].norm(dim=-1).numpy()

    phase_reports = []
    for ph in phases:
        cur = prod_base.copy()
        if ph["drift_sigma"] > 0:
            cur += rng.normal(0, ph["drift_sigma"], size=cur.shape).astype(np.float32)
            cur[:, :, 2] += ph["bias_vx"]  # dérive progressive sur vx

        cur_feats = summarize_features(cur)
        drift_tests = {}
        drifted_features = 0
        for col, ref_v in ref_feats.items():
            stat, p_val = ks_2samp(ref_v, cur_feats[col])
            w_dist = wasserstein_distance(ref_v, cur_feats[col])
            is_drifted = bool(p_val < KS_P_THRESHOLD)
            if is_drifted:
                drifted_features += 1
            drift_tests[col] = {
                "ks_stat": round(float(stat), 4),
                "ks_p_value": round(float(p_val), 6),
                "wasserstein": round(float(w_dist), 4),
                "drift_detected": is_drifted,
            }

        # Prédictions en production avec modalités manquantes simulées
        n_cur = len(cur)
        has_traj = torch.from_numpy(rng.random(n_cur) >= ph["miss_rate"])
        with torch.no_grad():
            c_norm = (torch.from_numpy(cur) - mean) / std
            c_traj = torch.from_numpy(cur[:, :, :2])
            c_pred = ts_model(c_norm, c_traj, torch.ones(n_cur, dtype=torch.bool), has_traj)
            cur_pred_disp = c_pred[:, -1, :].norm(dim=-1).numpy()

        pred_ks_stat, pred_ks_p = ks_2samp(ref_pred_disp, cur_pred_disp)
        alert = bool(drifted_features >= 2 or ph["miss_rate"] > MISSING_RATE_THRESHOLD)

        phase_reports.append({
            "phase": ph["name"],
            "missing_traj_rate": ph["miss_rate"],
            "drifted_features_count": drifted_features,
            "feature_drift": drift_tests,
            "prediction_drift": {
                "ks_stat": round(float(pred_ks_stat), 4),
                "ks_p_value": round(float(pred_ks_p), 6),
                "mean_pred_disp_m": round(float(cur_pred_disp.mean()), 3),
            },
            "alert_triggered": alert,
        })
        print(f"{ph['name']:<26} | drifted_feats={drifted_features}/4 | miss={ph['miss_rate']:.0%} | ALERT={alert}")

    # Graphique
    names = [p["phase"].split(" (")[1].rstrip(")") for p in phase_reports]
    vx_w = [p["feature_drift"]["vx_mean"]["wasserstein"] for p in phase_reports]
    miss = [p["missing_traj_rate"] * 100 for p in phase_reports]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = ["tab:red" if p["alert_triggered"] else "tab:green" for p in phase_reports]
    axes[0].bar(names, vx_w, color=colors)
    axes[0].set_title("Dérive des données : Distance de Wasserstein (vx)")
    axes[0].set_ylabel("Distance de Wasserstein")
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].plot(names, miss, "o-", color="tab:orange", label="Modalité absente (%)")
    axes[1].axhline(MISSING_RATE_THRESHOLD * 100, color="tab:red", linestyle="--", label="Seuil d'alerte (25 %)")
    axes[1].set_title("Taux de modalités manquantes & Seuil d'alerte")
    axes[1].set_ylabel("%")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("reports/plots/drift_monitoring.png", dpi=150)
    plt.close(fig)

    out = {
        "thresholds": {"ks_p_value": KS_P_THRESHOLD, "missing_rate": MISSING_RATE_THRESHOLD},
        "phases": phase_reports,
    }
    with open("reports/drift_report.json", "w") as f:
        json.dump(out, f, indent=2)
    print("✅ Sauvegardé : reports/drift_report.json et reports/plots/drift_monitoring.png")
    return out


if __name__ == "__main__":
    run_drift_simulation()
