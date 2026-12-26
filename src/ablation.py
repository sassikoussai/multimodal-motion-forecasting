"""
src/ablation.py
---------------
Tâche 5 — Partie C : Études d'ablation multi-graines.

Retire ou remplace UN SEUL composant à la fois par rapport au modèle complet
(avec les meilleurs hyperparamètres Optuna s'ils existent) sur 5 graines :
  1. Modèle complet (Cross-Attention)
  2. Sans modalité sensor (trajectory seule)
  3. Sans modalité trajectory (sensor seule)
  4. Fusion retenue -> concaténation
  5. Fusion retenue -> fusion tardive (moyenne des prédictions unimodales)
  6. Sans modality dropout (p = 0.0)
  7. Encodeurs figés (freeze_encoders = True)
  8. Attention à 1 tête (heads = 1)

Sorties :
  - reports/ablation_results.json
  - reports/plots/ablation.png

Usage :
  python -m src.ablation
"""

import json
import os
import time
from copy import deepcopy
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from src.data.dataset import make_dataloader
from src.eval_rigorous import SEEDS, bootstrap_ci
from src.optimize import build_model_from_trial_cfg, build_optimizer
from src.train import load_cfg, run_epoch, set_seed


def load_best_fusion_cfg() -> tuple[dict, float]:
    """Charge la meilleure config fusion depuis Optuna si disponible."""
    cfg = load_cfg()
    lr_fus = float(cfg["train"]["lr"])
    opt_path = "reports/optuna_results.json"
    if os.path.exists(opt_path):
        with open(opt_path) as f:
            opt = json.load(f)
        bp = opt["models"]["fusion"]["best_params"]
        cfg["embed_dim"] = bp["embed_dim"]
        cfg["fusion"]["dim"] = bp["embed_dim"] * 2
        cfg["fusion"]["dropout"] = bp["dropout"]
        cfg["fusion"]["heads"] = bp.get("heads", 4)
        cfg["modality_dropout"] = bp.get("modality_dropout", 0.0)
        cfg["train"]["batch_size"] = bp["batch_size"]
        cfg["train"]["weight_decay"] = bp["weight_decay"]
        cfg["train"]["lr"] = bp["lr_enc"]
        lr_fus = bp.get("lr_fus", bp["lr_enc"])
    return cfg, lr_fus


def train_and_eval_variant(
    variant_name: str,
    model_type: str,
    cfg: dict,
    lr_fus: float,
    mask_override: Dict[str, bool] | None = None,
    processed_dir: str = "data/processed",
) -> dict:
    """Entraîne et évalue une variante d'ablation sur les 5 graines."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bs = cfg["train"]["batch_size"]
    lr_enc = float(cfg["train"]["lr"])
    wd = float(cfg["train"]["weight_decay"])

    seed_ades, seed_fdes, seed_maes = [], [], []
    sample_ades = []

    for s in SEEDS:
        set_seed(s)
        train_loader = make_dataloader(processed_dir, "train", bs, 0, augment=True)
        val_loader = make_dataloader(processed_dir, "val", bs, 0, augment=False)
        test_loader = make_dataloader(processed_dir, "test", bs, 0, augment=False)

        if model_type == "late":
            # Fusion tardive : moyenne des prédictions de 2 modèles unimodaux indépendants
            m_s = build_model_from_trial_cfg("unimodal_sensor", cfg).to(device)
            m_t = build_model_from_trial_cfg("unimodal_traj", cfg).to(device)
            for mod in (m_s, m_t):
                opt = torch.optim.AdamW(mod.parameters(), lr=lr_enc, weight_decay=wd)
                crit = nn.MSELoss()
                best_v, best_st, no_i = float("inf"), None, 0
                for _ in range(50):
                    run_epoch(mod, train_loader, opt, crit, device, train=True)
                    vl = run_epoch(mod, val_loader, opt, crit, device, train=False)
                    if vl["loss"] < best_v:
                        best_v = vl["loss"]
                        best_st = {k: v.cpu().clone() for k, v in mod.state_dict().items()}
                        no_i = 0
                    else:
                        no_i += 1
                        if no_i >= 10:
                            break
                if best_st is not None:
                    mod.load_state_dict(best_st)
                mod.eval()

            all_p, all_y = [], []
            with torch.no_grad():
                for batch in test_loader:
                    inputs = {m: t.to(device) for m, t in batch["inputs"].items()}
                    y = batch["y"].to(device)
                    pred = 0.5 * (
                        m_s({"inputs": inputs, "mask": batch["mask"]})
                        + m_t({"inputs": inputs, "mask": batch["mask"]})
                    )
                    h = min(pred.shape[1], y.shape[1])
                    all_p.append(pred[:, :h].cpu())
                    all_y.append(y[:, :h].cpu())
        else:
            model = build_model_from_trial_cfg(model_type, cfg).to(device)
            optimizer = build_optimizer(model_type, model, lr_enc, lr_fus, wd)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
            criterion = nn.MSELoss()

            def _apply_mask(b_mask):
                if mask_override is None:
                    return b_mask
                return {k: torch.full_like(v, mask_override.get(k, True)) for k, v in b_mask.items()}

            best_v, best_st, no_i = float("inf"), None, 0
            for _ in range(50):
                model.train(True)
                for batch in train_loader:
                    inputs = {m: t.to(device) for m, t in batch["inputs"].items()}
                    y = batch["y"].to(device)
                    pred = model({"inputs": inputs, "mask": _apply_mask(batch["mask"])})
                    h = min(pred.shape[1], y.shape[1])
                    loss = criterion(pred[:, :h], y[:, :h])
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

                model.eval()
                val_loss = 0.0
                with torch.no_grad():
                    for batch in val_loader:
                        inputs = {m: t.to(device) for m, t in batch["inputs"].items()}
                        y = batch["y"].to(device)
                        pred = model({"inputs": inputs, "mask": _apply_mask(batch["mask"])})
                        h = min(pred.shape[1], y.shape[1])
                        val_loss += criterion(pred[:, :h], y[:, :h]).item() * y.size(0)
                val_loss /= max(len(val_loader.dataset), 1)
                scheduler.step(val_loss)

                if val_loss < best_v:
                    best_v = val_loss
                    best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    no_i = 0
                else:
                    no_i += 1
                    if no_i >= 10:
                        break

            if best_st is not None:
                model.load_state_dict(best_st)
            model.eval()

            all_p, all_y = [], []
            with torch.no_grad():
                for batch in test_loader:
                    inputs = {m: t.to(device) for m, t in batch["inputs"].items()}
                    y = batch["y"].to(device)
                    pred = model({"inputs": inputs, "mask": _apply_mask(batch["mask"])})
                    h = min(pred.shape[1], y.shape[1])
                    all_p.append(pred[:, :h].cpu())
                    all_y.append(y[:, :h].cpu())

        preds, targets = torch.cat(all_p), torch.cat(all_y)
        diff = preds - targets
        ade_vec = diff.norm(dim=-1).mean(dim=-1).numpy()
        seed_ades.append(float(ade_vec.mean()))
        seed_fdes.append(float(diff.norm(dim=-1)[:, -1].mean().item()))
        seed_maes.append(float(diff.abs().mean().item()))
        sample_ades.append(ade_vec)

    mean_sample_ade = np.mean(np.stack(sample_ades, axis=0), axis=0)
    ci_low, ci_high = bootstrap_ci(mean_sample_ade)
    return {
        "ade_mean": float(np.mean(seed_ades)),
        "ade_std": float(np.std(seed_ades, ddof=1)),
        "ade_ci95": [ci_low, ci_high],
        "fde_mean": float(np.mean(seed_fdes)),
        "fde_std": float(np.std(seed_fdes, ddof=1)),
        "mae_mean": float(np.mean(seed_maes)),
    }


def main():
    t0 = time.time()
    base_cfg, lr_fus = load_best_fusion_cfg()
    os.makedirs("reports/plots", exist_ok=True)

    variants = [
        ("Modèle complet (Cross-Attention)", "fusion", deepcopy(base_cfg), None),
        ("Sans modalité sensor (traj seule)", "fusion", deepcopy(base_cfg), {"sensor": False, "trajectory": True}),
        ("Sans modalité trajectory (sensor seule)", "fusion", deepcopy(base_cfg), {"sensor": True, "trajectory": False}),
        ("Fusion -> concaténation", "concat", deepcopy(base_cfg), None),
        ("Fusion -> tardive (moyenne)", "late", deepcopy(base_cfg), None),
    ]

    cfg_no_drop = deepcopy(base_cfg)
    cfg_no_drop["modality_dropout"] = 0.0
    variants.append(("Sans modality dropout (p=0.0)", "fusion", cfg_no_drop, None))

    cfg_frozen = deepcopy(base_cfg)
    cfg_frozen["freeze_encoders"] = True
    variants.append(("Encodeurs figés (freeze=True)", "fusion", cfg_frozen, None))

    cfg_1head = deepcopy(base_cfg)
    cfg_1head["fusion"]["heads"] = 1
    variants.append(("Cross-Attention 1 tête (heads=1)", "fusion", cfg_1head, None))

    results = {}
    base_ade = None

    print("=== Étude d'ablation (5 graines par configuration) ===")
    for name, mtype, cfg, m_ovr in variants:
        res = train_and_eval_variant(name, mtype, cfg, lr_fus, mask_override=m_ovr)
        if base_ade is None:
            base_ade = res["ade_mean"]
        res["delta_ade_vs_full"] = round(res["ade_mean"] - base_ade, 4)
        results[name] = res
        print(
            f"  {name:<40} | ADE={res['ade_mean']:.4f}±{res['ade_std']:.4f} "
            f"| Δ={res['delta_ade_vs_full']:+.4f}"
        )

    # Graphique d'ablation
    names = list(results.keys())[::-1]
    means = [results[k]["ade_mean"] for k in names]
    stds = [results[k]["ade_std"] for k in names]

    fig, ax = plt.subplots(figsize=(10, 5))
    y_pos = np.arange(len(names))
    colors = ["tab:green" if n.startswith("Modèle complet") else "tab:blue" for n in names]
    ax.barh(y_pos, means, xerr=stds, color=colors, alpha=0.85, capsize=4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("ADE Test (m) — plus bas = meilleur")
    ax.set_title("Étude d'ablation (moyenne ± écart-type sur 5 graines)")
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig("reports/plots/ablation.png", dpi=150)
    plt.close(fig)

    out = {"elapsed_s": round(time.time() - t0, 2), "variants": results}
    with open("reports/ablation_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\n✅ Sauvegardé : reports/ablation_results.json et reports/plots/ablation.png")
    return out


if __name__ == "__main__":
    main()
