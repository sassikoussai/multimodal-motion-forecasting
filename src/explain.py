"""
src/explain.py
--------------
Tâche 5 — Partie E : Explicabilité (XAI) multimodale.

E.1 Contribution des modalités :
  - Valeurs de Shapley exactes (4 combinaisons : {}, {sensor}, {traj}, {sensor, traj})
  - Analyse des interactions (projection EMAP, Hessel & Lee 2020)
  - Répartition par sous-groupe (quasi-stationnaire vs en mouvement)

E.2 Explications intra-modalité :
  - Integrated Gradients sur `sensor` (20, 7) et `trajectory` (20, 2)
  - Poids d'attention croisée (à interpréter avec prudence)

E.3 Évaluation des explications :
  - Test de fidélité (courbe de suppression top-k % vs aléatoire)
  - Test de cohérence (sanity check par randomisation des poids)
  - Galerie d'exemples commentés (meilleur vs pire échantillon de test)

Sorties :
  - reports/xai_results.json
  - reports/plots/xai_summary.png
  - reports/plots/xai_gallery.png

Usage :
  python -m src.explain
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
from scipy.stats import spearmanr

from src.ablation import load_best_fusion_cfg
from src.data.dataset import make_dataloader
from src.robustness import train_reference_model
from src.train import compute_metrics

SENSOR_COLS = ["rel_x", "rel_y", "vx", "vy", "ax", "ay", "yaw_rate"]


def eval_coalition(model, inputs, targets, use_sensor: bool, use_traj: bool) -> torch.Tensor:
    """Évalue le modèle sur une coalition de modalités et retourne les prédictions (N, H, 2)."""
    with torch.no_grad():
        pred = model({
            "inputs": inputs,
            "mask": {"sensor": use_sensor, "trajectory": use_traj},
        })
    h = min(pred.shape[1], targets.shape[1])
    return pred[:, :h]


def compute_shapley_and_emap(model, inputs, targets) -> dict:
    """Calcule les valeurs de Shapley exactes et l'analyse d'interaction EMAP."""
    p_00 = eval_coalition(model, inputs, targets, False, False)
    p_10 = eval_coalition(model, inputs, targets, True, False)
    p_01 = eval_coalition(model, inputs, targets, False, True)
    p_11 = eval_coalition(model, inputs, targets, True, True)

    h = p_11.shape[1]
    y = targets[:, :h]

    # Valeur v(S) = -ADE(S) (plus c'est grand, meilleure est la prédiction)
    v_00 = -compute_metrics(p_00, y)["ade"]
    v_10 = -compute_metrics(p_10, y)["ade"]
    v_01 = -compute_metrics(p_01, y)["ade"]
    v_11 = -compute_metrics(p_11, y)["ade"]

    phi_sensor = 0.5 * (v_10 - v_00) + 0.5 * (v_11 - v_01)
    phi_traj = 0.5 * (v_01 - v_00) + 0.5 * (v_11 - v_10)

    # EMAP : f_EMAP(s_i, t_i) = E_t[f(s_i, t)] + E_s[f(s, t_i)] - E_{s,t}[f(s, t)]
    n = y.size(0)
    grid_preds = torch.zeros(n, n, h, 2, device=y.device)
    with torch.no_grad():
        for i in range(n):
            s_rep = inputs["sensor"][i : i + 1].expand(n, -1, -1)
            t_all = inputs["trajectory"]
            p = model({"inputs": {"sensor": s_rep, "trajectory": t_all}, "mask": {"sensor": True, "trajectory": True}})
            grid_preds[i] = p[:, :h]

    e_t = grid_preds.mean(dim=1)         # (N, H, 2)
    e_s = grid_preds.mean(dim=0)         # (N, H, 2)
    e_st = grid_preds.mean(dim=(0, 1))   # (H, 2)
    emap_pred = e_t + e_s - e_st.unsqueeze(0)

    ade_full = -v_11
    ade_emap = compute_metrics(emap_pred, y)["ade"]

    # Répartition par sous-groupe (quasi-stationnaire vs en mouvement)
    disp = y[:, -1, :].norm(dim=-1)
    ade_11_vec = (p_11 - y).norm(dim=-1).mean(dim=-1)
    ade_10_vec = (p_10 - y).norm(dim=-1).mean(dim=-1)
    ade_01_vec = (p_01 - y).norm(dim=-1).mean(dim=-1)
    ade_00_vec = (p_00 - y).norm(dim=-1).mean(dim=-1)

    subgroups = {}
    for label, m in [("quasi_stationary", disp < 0.5), ("moving", disp >= 0.5)]:
        if m.any():
            vs00 = -ade_00_vec[m].mean().item()
            vs10 = -ade_10_vec[m].mean().item()
            vs01 = -ade_01_vec[m].mean().item()
            vs11 = -ade_11_vec[m].mean().item()
            subgroups[label] = {
                "count": int(m.sum().item()),
                "phi_sensor": float(0.5 * (vs10 - vs00) + 0.5 * (vs11 - vs01)),
                "phi_traj": float(0.5 * (vs01 - vs00) + 0.5 * (vs11 - vs10)),
                "ade_full": float(-vs11),
            }

    return {
        "coalition_ade": {
            "none": float(-v_00),
            "sensor_only": float(-v_10),
            "traj_only": float(-v_01),
            "both": float(-v_11),
        },
        "shapley_values": {
            "sensor": float(phi_sensor),
            "trajectory": float(phi_traj),
        },
        "emap_interaction": {
            "ade_full_model": float(ade_full),
            "ade_emap_additive": float(ade_emap),
            "interaction_gain_m": float(ade_emap - ade_full),
        },
        "subgroups": subgroups,
    }


def integrated_gradients(model, inputs, steps: int = 20):
    """
    Calcule Integrated Gradients sur `sensor` (N, 20, 7) et `trajectory` (N, 20, 2)
    par rapport à une baseline nulle (scalaire cible = norme L2 moyenne des prédictions).
    """
    model.eval()
    s_in = inputs["sensor"].detach()
    t_in = inputs["trajectory"].detach()

    ig_s = torch.zeros_like(s_in)
    ig_t = torch.zeros_like(t_in)

    for alpha in np.linspace(1.0 / steps, 1.0, steps):
        s_step = (s_in * float(alpha)).clone().detach().requires_grad_(True)
        t_step = (t_in * float(alpha)).clone().detach().requires_grad_(True)
        pred = model({"inputs": {"sensor": s_step, "trajectory": t_step}, "mask": {"sensor": True, "trajectory": True}})
        # Scalaire différentiable : énergie de la trajectoire prédite
        score = pred.pow(2).sum()
        score.backward()
        ig_s += s_step.grad.detach()
        ig_t += t_step.grad.detach()

    ig_s = (s_in * (ig_s / steps)).abs()
    ig_t = (t_in * (ig_t / steps)).abs()
    return ig_s, ig_t


def extract_cross_attention_weights(model, inputs) -> dict:
    """Extrait les poids d'attention croisée (avec avertissement méthodologique)."""
    model.eval()
    with torch.no_grad():
        s_emb = model.encoders["sensor"](inputs["sensor"]).unsqueeze(1)
        t_emb = model.encoders["trajectory"](inputs["trajectory"]).unsqueeze(1)
        _, w_s2t = model.fusion.attn_a2b(query=s_emb, key=t_emb, value=t_emb, need_weights=True)
        _, w_t2s = model.fusion.attn_b2a(query=t_emb, key=s_emb, value=s_emb, need_weights=True)
    return {
        "sensor_to_traj_mean_weight": float(w_s2t.mean().item()),
        "traj_to_sensor_mean_weight": float(w_t2s.mean().item()),
        "note": "Attention moyenne sur 1 token résumé ; à interpréter avec prudence (Jain & Wallace, 2019).",
    }


def fidelity_deletion_test(model, inputs, targets, ig_s, ratios=(0.0, 0.2, 0.4, 0.6, 0.8), seed: int = 42) -> dict:
    """Courbe de suppression : masque les top-k% éléments importants (IG) vs aléatoires."""
    rng = np.random.default_rng(seed)
    n, t_len, c_len = inputs["sensor"].shape
    total_elems = t_len * c_len
    flat_ig = ig_s.view(n, total_elems)
    h = min(targets.shape[1], 30)
    y = targets[:, :h]

    ade_ig, ade_rand = [], []
    for r in ratios:
        k = int(total_elems * r)
        if k == 0:
            p = eval_coalition(model, inputs, targets, True, True)
            val = compute_metrics(p, y)["ade"]
            ade_ig.append(val)
            ade_rand.append(val)
            continue

        # Masquage top-k IG
        s_ig = inputs["sensor"].clone().view(n, total_elems)
        top_idx = torch.topk(flat_ig, k=k, dim=1).indices
        s_ig.scatter_(1, top_idx, 0.0)
        p_ig = eval_coalition(model, {"sensor": s_ig.view(n, t_len, c_len), "trajectory": inputs["trajectory"]}, targets, True, True)
        ade_ig.append(compute_metrics(p_ig, y)["ade"])

        # Masquage k aléatoire
        s_rnd = inputs["sensor"].clone().view(n, total_elems)
        for i in range(n):
            r_idx = rng.choice(total_elems, size=k, replace=False)
            s_rnd[i, r_idx] = 0.0
        p_rnd = eval_coalition(model, {"sensor": s_rnd.view(n, t_len, c_len), "trajectory": inputs["trajectory"]}, targets, True, True)
        ade_rand.append(compute_metrics(p_rnd, y)["ade"])

    return {
        "ratios": list(ratios),
        "ade_ig_deletion": [float(v) for v in ade_ig],
        "ade_random_deletion": [float(v) for v in ade_rand],
    }


def sanity_check_randomization(model, inputs, ig_s_orig) -> dict:
    """Sanity check (Adebayo et al. 2018) : randomise les poids du modèle et compare les cartes IG."""
    rand_model = deepcopy(model)
    for m in rand_model.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()
    ig_s_rand, _ = integrated_gradients(rand_model, inputs, steps=15)

    v1 = ig_s_orig.flatten().cpu().numpy()
    v2 = ig_s_rand.flatten().cpu().numpy()
    corr, p_val = spearmanr(v1, v2)
    return {
        "spearman_corr_orig_vs_randomized": float(0.0 if np.isnan(corr) else corr),
        "p_value": float(1.0 if np.isnan(p_val) else p_val),
    }


def main():
    t0 = time.time()
    cfg, lr_fus = load_best_fusion_cfg()
    os.makedirs("reports/plots", exist_ok=True)
    test_loader = make_dataloader("data/processed", "test", 64, 0, augment=False)
    batch = next(iter(test_loader))

    model, device = train_reference_model("fusion", cfg, lr_fus)
    inputs = {m: t.to(device) for m, t in batch["inputs"].items()}
    targets = batch["y"].to(device)

    # E.1 Shapley & EMAP
    e1 = compute_shapley_and_emap(model, inputs, targets)

    # E.2 Integrated Gradients & Attention
    ig_s, ig_t = integrated_gradients(model, inputs, steps=20)
    channel_imp = ig_s.mean(dim=(0, 1)).cpu().numpy()
    time_imp_s = ig_s.mean(dim=(0, 2)).cpu().numpy()
    time_imp_t = ig_t.mean(dim=(0, 2)).cpu().numpy()
    attn_info = extract_cross_attention_weights(model, inputs)

    # E.3 Fidélité & Sanity check
    fidelity = fidelity_deletion_test(model, inputs, targets, ig_s)
    sanity = sanity_check_randomization(model, inputs, ig_s)

    # --- Graphique 1 : Synthèse XAI ---
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # Shapley modalités
    axes[0, 0].bar(["Sensor", "Trajectory"], [e1["shapley_values"]["sensor"], e1["shapley_values"]["trajectory"]], color=["tab:blue", "tab:orange"])
    axes[0, 0].set_title("E.1 — Valeurs de Shapley par modalité (gain -ADE)")
    axes[0, 0].set_ylabel("Contribution Shapley (m)")
    axes[0, 0].grid(True, axis="y", alpha=0.3)

    # Importance des 7 capteurs (IG)
    axes[0, 1].barh(SENSOR_COLS, channel_imp, color="tab:green")
    axes[0, 1].set_title("E.2 — Importance des capteurs (Integrated Gradients)")
    axes[0, 1].set_xlabel("Attribution moyenne |IG|")
    axes[0, 1].grid(True, axis="x", alpha=0.3)

    # Importance temporelle (20 pas passés)
    axes[1, 0].plot(range(-20, 0), time_imp_s / (time_imp_s.max() + 1e-8), "o-", label="Sensor (norm.)")
    axes[1, 0].plot(range(-20, 0), time_imp_t / (time_imp_t.max() + 1e-8), "s-", label="Trajectory (norm.)")
    axes[1, 0].set_title("E.2 — Saillance temporelle sur les 2 s passées")
    axes[1, 0].set_xlabel("Pas de temps passé (0.1 s)")
    axes[1, 0].set_ylabel("Importance normalisée")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Fidélité (suppression)
    pct = [int(r * 100) for r in fidelity["ratios"]]
    axes[1, 1].plot(pct, fidelity["ade_ig_deletion"], "o-", color="tab:red", label="Suppression top-k% IG")
    axes[1, 1].plot(pct, fidelity["ade_random_deletion"], "s--", color="tab:gray", label="Suppression aléatoire")
    axes[1, 1].set_title("E.3 — Test de fidélité (courbe de suppression)")
    axes[1, 1].set_xlabel("% d'éléments masqués")
    axes[1, 1].set_ylabel("ADE Test (m)")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("reports/plots/xai_summary.png", dpi=150)
    plt.close(fig)

    # --- Graphique 2 : Galerie meilleur vs pire exemple ---
    preds = eval_coalition(model, inputs, targets, True, True)
    h = preds.shape[1]
    ade_vec = (preds - targets[:, :h]).norm(dim=-1).mean(dim=-1).cpu().numpy()
    best_i, worst_i = int(np.argmin(ade_vec)), int(np.argmax(ade_vec))

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for row, (idx, title) in enumerate([(best_i, f"Meilleur exemple #{best_i} (ADE={ade_vec[best_i]:.2f}m)"),
                                         (worst_i, f"Pire exemple #{worst_i} (ADE={ade_vec[worst_i]:.2f}m)")]):
        im = axes[row, 0].imshow(ig_s[idx].cpu().numpy().T, aspect="auto", cmap="viridis")
        axes[row, 0].set_yticks(range(len(SENSOR_COLS)))
        axes[row, 0].set_yticklabels(SENSOR_COLS, fontsize=8)
        axes[row, 0].set_title(f"{title} — Carte IG capteurs")
        axes[row, 0].set_xlabel("Temps passé (0..19)")
        plt.colorbar(im, ax=axes[row, 0], fraction=0.046)

        y_true = targets[idx, :h].cpu().numpy()
        y_pred = preds[idx].cpu().numpy()
        axes[row, 1].plot(y_true[:, 0], y_true[:, 1], "g-o", markersize=3, label="Réel")
        axes[row, 1].plot(y_pred[:, 0], y_pred[:, 1], "r--x", markersize=3, label="Prédit")
        axes[row, 1].set_title(f"{title} — Trajectoire")
        axes[row, 1].set_xlabel("x (m)")
        axes[row, 1].set_ylabel("y (m)")
        axes[row, 1].legend()
        axes[row, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("reports/plots/xai_gallery.png", dpi=150)
    plt.close(fig)

    out = {
        "elapsed_s": round(time.time() - t0, 2),
        "e1_modality_contributions": e1,
        "e2_sensor_channel_importance": {col: float(val) for col, val in zip(SENSOR_COLS, channel_imp)},
        "e2_cross_attention": attn_info,
        "e3_fidelity_deletion": fidelity,
        "e3_sanity_check": sanity,
        "gallery_examples": {"best_idx": best_i, "best_ade": float(ade_vec[best_i]),
                             "worst_idx": worst_i, "worst_ade": float(ade_vec[worst_i])},
    }
    with open("reports/xai_results.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== Résultats XAI ===")
    print("Shapley :", e1["shapley_values"])
    print("EMAP    :", e1["emap_interaction"])
    print("Sanity  :", sanity)
    print("✅ Sauvegardé : reports/xai_results.json, xai_summary.png, xai_gallery.png")
    return out


if __name__ == "__main__":
    main()
