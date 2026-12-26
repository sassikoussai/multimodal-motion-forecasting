"""
src/eval_rigorous.py
--------------------
Tâche 5 — Partie A : Protocole d'évaluation rigoureux.

1. Entraîne chaque modèle (unimodal_sensor, unimodal_traj, concat, fusion)
   sur 5 graines [42, 0, 1, 2, 3].
2. Calcule moyenne ± écart-type et IC à 95 % par bootstrap sur le test set.
3. Applique le test statistique de Wilcoxon (fusion vs meilleur unimodal,
   fusion vs concat) sur les scores par graine et par échantillon de test.
4. Réalise une analyse d'erreurs (pires vs meilleures prédictions,
   lien avec le déplacement / vitesse du véhicule) + graphique.

Sorties :
  - reports/eval_rigorous.json
  - reports/plots/error_analysis.png

Usage :
  python -m src.eval_rigorous
"""

import json
import math
import os
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import wilcoxon

from src.data.dataset import make_dataloader
from src.train import build_model, compute_metrics, load_cfg, run_epoch, set_seed

SEEDS = [42, 0, 1, 2, 3]
MODELS = ["unimodal_sensor", "unimodal_traj", "concat", "fusion"]


def train_single_seed(
    model_name: str,
    seed: int,
    cfg: dict,
    processed_dir: str = "data/processed",
) -> Tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Entraîne un modèle pour une graine donnée et retourne (test_metrics, per_sample_ade, preds, targets)."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_cfg = cfg.get("train", {})
    epochs = train_cfg.get("epochs", 50)
    batch_size = train_cfg.get("batch_size", 64)
    lr = float(train_cfg.get("lr", 1e-3))
    wd = float(train_cfg.get("weight_decay", 1e-4))
    patience = train_cfg.get("patience", 10)

    train_loader = make_dataloader(processed_dir, "train", batch_size, 0, augment=True)
    val_loader = make_dataloader(processed_dir, "val", batch_size, 0, augment=False)
    test_loader = make_dataloader(processed_dir, "test", batch_size, 0, augment=False)

    model = build_model(model_name, dict(cfg)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=patience // 2
    )
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_state = None
    no_improve = 0

    for _epoch in range(1, epochs + 1):
        run_epoch(model, train_loader, optimizer, criterion, device, train=True)
        vl = run_epoch(model, val_loader, optimizer, criterion, device, train=False)
        scheduler.step(vl["loss"])

        if vl["loss"] < best_val_loss:
            best_val_loss = vl["loss"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    all_pred, all_target = [], []
    with torch.no_grad():
        for batch in test_loader:
            inputs = {m: t.to(device) for m, t in batch["inputs"].items()}
            mask = batch["mask"]
            y = batch["y"].to(device)
            pred = model({"inputs": inputs, "mask": mask})
            h = min(pred.shape[1], y.shape[1])
            all_pred.append(pred[:, :h].cpu())
            all_target.append(y[:, :h].cpu())

    preds = torch.cat(all_pred)
    targets = torch.cat(all_target)
    metrics = compute_metrics(preds, targets)
    per_sample_ade = (preds - targets).norm(dim=-1).mean(dim=-1).numpy()
    return metrics, per_sample_ade, preds.numpy(), targets.numpy()


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, alpha: float = 0.05, seed: int = 42) -> Tuple[float, float]:
    """Intervalle de confiance à (1 - alpha) par bootstrap sur les échantillons de test."""
    rng = np.random.default_rng(seed)
    n = len(values)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[i] = values[idx].mean()
    low = float(np.percentile(means, 100 * (alpha / 2)))
    high = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return low, high


def safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> dict:
    """Test de Wilcoxon apparié avec gestion des égalités exactes."""
    diff = a - b
    if np.allclose(diff, 0):
        return {"statistic": 0.0, "p_value": 1.0}
    stat, p = wilcoxon(a, b, zero_method="wilcox")
    return {"statistic": float(stat), "p_value": float(p)}


def run_rigorous_eval(
    seeds: List[int] = SEEDS,
    models: List[str] = MODELS,
    processed_dir: str = "data/processed",
    reports_dir: str = "reports",
) -> dict:
    cfg = load_cfg()
    os.makedirs(os.path.join(reports_dir, "plots"), exist_ok=True)

    summary = {}
    per_seed_scores: Dict[str, Dict[str, List[float]]] = {}
    per_sample_ade_all: Dict[str, List[np.ndarray]] = {}
    fusion_preds_runs = []
    test_targets = None

    t_start = time.time()
    for m_name in models:
        print(f"\n=== Modèle : {m_name} ({len(seeds)} graines) ===")
        seed_metrics = {"ade": [], "fde": [], "mae": [], "rmse": []}
        sample_ades = []

        for s in seeds:
            m_res, s_ade, preds, targets = train_single_seed(m_name, s, cfg, processed_dir)
            for k in seed_metrics:
                seed_metrics[k].append(m_res[k])
            sample_ades.append(s_ade)
            if m_name == "fusion":
                fusion_preds_runs.append(preds)
            if test_targets is None:
                test_targets = targets
            print(f"  seed={s:2d} | ADE={m_res['ade']:.4f} | FDE={m_res['fde']:.4f} | MAE={m_res['mae']:.4f}")

        per_seed_scores[m_name] = seed_metrics
        per_sample_ade_all[m_name] = sample_ades

        # Moyenne des erreurs par échantillon sur les graines -> bootstrap IC 95%
        mean_sample_ade = np.mean(np.stack(sample_ades, axis=0), axis=0)
        ci_low, ci_high = bootstrap_ci(mean_sample_ade)

        summary[m_name] = {
            metric: {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)),
                "values": [float(v) for v in vals],
            }
            for metric, vals in seed_metrics.items()
        }
        summary[m_name]["ade_bootstrap_ci95"] = [ci_low, ci_high]

    # --- Tests statistiques (Wilcoxon) ---
    unimodal_candidates = ["unimodal_sensor", "unimodal_traj"]
    best_unimodal = min(unimodal_candidates, key=lambda m: summary[m]["ade"]["mean"])

    fusion_seed_ade = np.array(per_seed_scores["fusion"]["ade"])
    best_uni_seed_ade = np.array(per_seed_scores[best_unimodal]["ade"])
    concat_seed_ade = np.array(per_seed_scores["concat"]["ade"])

    fusion_sample_ade = np.mean(np.stack(per_sample_ade_all["fusion"], axis=0), axis=0)
    best_uni_sample_ade = np.mean(np.stack(per_sample_ade_all[best_unimodal], axis=0), axis=0)
    concat_sample_ade = np.mean(np.stack(per_sample_ade_all["concat"], axis=0), axis=0)

    stat_tests = {
        "best_unimodal": best_unimodal,
        "per_seed_wilcoxon": {
            f"fusion_vs_{best_unimodal}": safe_wilcoxon(fusion_seed_ade, best_uni_seed_ade),
            "fusion_vs_concat": safe_wilcoxon(fusion_seed_ade, concat_seed_ade),
        },
        "per_sample_wilcoxon": {
            f"fusion_vs_{best_unimodal}": safe_wilcoxon(fusion_sample_ade, best_uni_sample_ade),
            "fusion_vs_concat": safe_wilcoxon(fusion_sample_ade, concat_sample_ade),
        },
    }

    # --- Analyse d'erreurs sur le test set (modèle fusion) ---
    mean_fusion_preds = np.mean(np.stack(fusion_preds_runs, axis=0), axis=0)
    sample_displacements = np.linalg.norm(test_targets[:, -1, :], axis=-1)
    order = np.argsort(fusion_sample_ade)[::-1]  # pire -> meilleure

    error_analysis = []
    for idx in order:
        error_analysis.append({
            "test_sample_idx": int(idx),
            "ade": float(fusion_sample_ade[idx]),
            "target_displacement_m": float(sample_displacements[idx]),
            "regime": "quasi_stationary" if sample_displacements[idx] < 0.5 else "moving",
        })

    # --- Graphique d'analyse d'erreurs ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # 1. Boxplot ADE par modèle (5 graines)
    axes[0].boxplot(
        [per_seed_scores[m]["ade"] for m in models],
        tick_labels=[m.replace("unimodal_", "uni_") for m in models],
    )
    axes[0].set_title("ADE sur 5 graines (Test)")
    axes[0].set_ylabel("ADE (m)")
    axes[0].grid(True, alpha=0.3)

    # 2. Erreur vs déplacement réel du véhicule
    axes[1].scatter(sample_displacements, fusion_sample_ade, color="tab:red", alpha=0.8)
    axes[1].set_title("Erreur ADE vs Déplacement réel")
    axes[1].set_xlabel("Déplacement final réel (m)")
    axes[1].set_ylabel("ADE fusion (m)")
    axes[1].grid(True, alpha=0.3)

    # 3. Pires vs Meilleure trajectoire
    worst_idx, best_idx = int(order[0]), int(order[-1])
    axes[2].plot(test_targets[worst_idx, :, 0], test_targets[worst_idx, :, 1], "k-", label=f"Réel (pire #{worst_idx})")
    axes[2].plot(mean_fusion_preds[worst_idx, :, 0], mean_fusion_preds[worst_idx, :, 1], "r--", label=f"Prédit (ADE={fusion_sample_ade[worst_idx]:.2f}m)")
    axes[2].plot(test_targets[best_idx, :, 0], test_targets[best_idx, :, 1], "g-", label=f"Réel (meilleur #{best_idx})")
    axes[2].plot(mean_fusion_preds[best_idx, :, 0], mean_fusion_preds[best_idx, :, 1], "b--", label=f"Prédit (ADE={fusion_sample_ade[best_idx]:.2f}m)")
    axes[2].set_title("Pire vs Meilleure prédiction (Test)")
    axes[2].set_xlabel("x (m)")
    axes[2].set_ylabel("y (m)")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(reports_dir, "plots", "error_analysis.png")
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)

    output = {
        "seeds": seeds,
        "elapsed_s": round(time.time() - t_start, 2),
        "summary": summary,
        "statistical_tests": stat_tests,
        "error_analysis": error_analysis,
    }

    out_path = os.path.join(reports_dir, "eval_rigorous.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)

    print("\n=== Résumé (moyenne ± écart-type, IC 95 % ADE) ===")
    for m_name in models:
        s = summary[m_name]
        ci = s["ade_bootstrap_ci95"]
        print(
            f"{m_name:<18} | ADE={s['ade']['mean']:.4f}±{s['ade']['std']:.4f} "
            f"[{ci[0]:.4f}, {ci[1]:.4f}] | FDE={s['fde']['mean']:.4f}±{s['fde']['std']:.4f}"
        )
    print("\nTests de Wilcoxon :", json.dumps(stat_tests, indent=2))
    print(f"Sauvegardé : {out_path} et {plot_path}")
    return output


if __name__ == "__main__":
    run_rigorous_eval()
