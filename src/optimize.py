"""
src/optimize.py
---------------
Tâche 5 — Partie B : Optimisation des hyperparamètres avec Optuna (TPE + MedianPruner).

- Budget fixe et équitable : n_trials = 15 pour CHAQUE modèle
  (unimodal_sensor, unimodal_traj, concat, fusion).
- Optimisation strictement sur l'ensemble de validation (val ADE).
- Traçabilité complète dans MLflow (runs imbriqués / nested runs).
- Ré-évaluation finale des meilleurs hyperparamètres sur 5 graines (test set).

Sorties :
  - reports/optuna_results.json
  - reports/plots/optuna_history.png
  - reports/plots/optuna_importance.png

Usage :
  python -m src.optimize
"""

import json
import os
import time
from copy import deepcopy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import optuna
import torch
import torch.nn as nn

from src.data.dataset import make_dataloader
from src.eval_rigorous import SEEDS, bootstrap_ci, safe_wilcoxon, train_single_seed
from src.models.encoders.sensor_encoder import SensorEncoder
from src.models.encoders.traj_encoder import TrajEncoder
from src.models.fusion.concat import ConcatFusion
from src.models.heads.regression_head import RegressionHead
from src.models.multimodal import MultimodalModel
from src.models.unimodal import UnimodalModel
from src.train import load_cfg, run_epoch, set_seed

optuna.logging.set_verbosity(optuna.logging.WARNING)

MODELS = ["unimodal_sensor", "unimodal_traj", "concat", "fusion"]


def build_model_from_trial_cfg(model_name: str, cfg: dict) -> nn.Module:
    """Construit le modèle en respectant embed_dim, heads, dropout, modality_dropout."""
    if model_name == "fusion":
        cfg_f = deepcopy(cfg)
        cfg_f["fusion"]["name"] = "cross_attention"
        return MultimodalModel(cfg_f)
    elif model_name == "concat":
        embed = cfg.get("embed_dim", 128)
        drop = cfg.get("fusion", {}).get("dropout", 0.1)

        class ConcatModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.enc_s = SensorEncoder(cfg.get("n_sensor_features", 7), embed, dropout=drop)
                self.enc_t = TrajEncoder(cfg.get("hist_len", 20), embed, dropout=drop)
                self.fusion = ConcatFusion(embed_dim=embed, n_modalities=2, out_dim=embed * 2)
                self.head = RegressionHead(in_dim=embed * 2, horizon=cfg.get("horizon", 30), dropout=drop)

            def forward(self, batch):
                s = self.enc_s(batch["inputs"]["sensor"])
                t = self.enc_t(batch["inputs"]["trajectory"])
                fused = self.fusion({"sensor": s, "trajectory": t}, {"sensor": True, "trajectory": True})
                return self.head(fused)

        return ConcatModel()
    elif model_name == "unimodal_sensor":
        return UnimodalModel("sensor", cfg)
    elif model_name == "unimodal_traj":
        return UnimodalModel("trajectory", cfg)
    raise ValueError(f"Modèle inconnu : {model_name}")


def build_optimizer(model_name: str, model: nn.Module, lr_enc: float, lr_fus: float, wd: float):
    """Taux d'apprentissage différenciés encodeurs vs fusion/tête."""
    if model_name in ("fusion", "concat"):
        enc_params, other_params = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if "enc" in name:
                enc_params.append(p)
            else:
                other_params.append(p)
        return torch.optim.AdamW([
            {"params": enc_params, "lr": lr_enc},
            {"params": other_params, "lr": lr_fus},
        ], weight_decay=wd)
    return torch.optim.AdamW(model.parameters(), lr=lr_enc, weight_decay=wd)


def optimize_model(
    model_name: str,
    base_cfg: dict,
    n_trials: int = 15,
    max_epochs: int = 35,
    processed_dir: str = "data/processed",
) -> optuna.Study:
    """Lance une étude Optuna TPE+MedianPruner pour un modèle avec suivi MLflow."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with mlflow.start_run(run_name=f"optuna_{model_name}"):
        mlflow.set_tag("stage", "optuna_hpo")
        mlflow.set_tag("model_type", model_name)
        mlflow.log_param("n_trials", n_trials)

        def objective(trial: optuna.Trial) -> float:
            set_seed(42)
            cfg = deepcopy(base_cfg)

            lr_enc = trial.suggest_float("lr_enc", 1e-4, 1e-2, log=True)
            embed_dim = trial.suggest_categorical("embed_dim", [64, 128, 256])
            batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
            dropout = trial.suggest_float("dropout", 0.0, 0.3, step=0.05)
            wd = trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True)

            cfg["embed_dim"] = embed_dim
            cfg["fusion"]["dim"] = embed_dim * 2
            cfg["fusion"]["dropout"] = dropout
            cfg["train"]["batch_size"] = batch_size
            cfg["train"]["weight_decay"] = wd
            cfg["train"]["lr"] = lr_enc

            if model_name in ("fusion", "concat"):
                lr_fus = trial.suggest_float("lr_fus", 1e-4, 1e-2, log=True)
            else:
                lr_fus = lr_enc

            if model_name == "fusion":
                heads = trial.suggest_categorical("heads", [2, 4])
                p_mod = trial.suggest_float("modality_dropout", 0.0, 0.4, step=0.1)
                cfg["fusion"]["heads"] = heads
                cfg["modality_dropout"] = p_mod

            train_loader = make_dataloader(processed_dir, "train", batch_size, 0, augment=True)
            val_loader = make_dataloader(processed_dir, "val", batch_size, 0, augment=False)

            model = build_model_from_trial_cfg(model_name, cfg).to(device)
            optimizer = build_optimizer(model_name, model, lr_enc, lr_fus, wd)
            criterion = nn.MSELoss()

            best_val_ade = float("inf")

            with mlflow.start_run(run_name=f"{model_name}_trial_{trial.number}", nested=True):
                mlflow.log_params(trial.params)
                for epoch in range(1, max_epochs + 1):
                    run_epoch(model, train_loader, optimizer, criterion, device, train=True)
                    vl = run_epoch(model, val_loader, optimizer, criterion, device, train=False)
                    val_ade = vl["ade"]
                    if val_ade < best_val_ade:
                        best_val_ade = val_ade

                    trial.report(val_ade, step=epoch)
                    if trial.should_prune():
                        mlflow.set_tag("pruned", "true")
                        mlflow.log_metric("best_val_ade", best_val_ade)
                        raise optuna.TrialPruned()

                mlflow.set_tag("pruned", "false")
                mlflow.log_metric("best_val_ade", best_val_ade)
            return best_val_ade

        study = optuna.create_study(
            study_name=f"study_{model_name}",
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10),
        )
        study.optimize(objective, n_trials=n_trials)

        mlflow.log_metric("best_val_ade", study.best_value)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})

    return study


def evaluate_best_on_test(model_name: str, best_params: dict, base_cfg: dict, processed_dir: str = "data/processed") -> dict:
    """Ré-entraîne la meilleure config Optuna sur 5 graines et évalue sur le test set."""
    cfg = deepcopy(base_cfg)
    cfg["embed_dim"] = best_params["embed_dim"]
    cfg["fusion"]["dim"] = best_params["embed_dim"] * 2
    cfg["fusion"]["dropout"] = best_params["dropout"]
    cfg["train"]["batch_size"] = best_params["batch_size"]
    cfg["train"]["weight_decay"] = best_params["weight_decay"]
    cfg["train"]["lr"] = best_params["lr_enc"]
    if "heads" in best_params:
        cfg["fusion"]["heads"] = best_params["heads"]
    if "modality_dropout" in best_params:
        cfg["modality_dropout"] = best_params["modality_dropout"]

    lr_fus = best_params.get("lr_fus", best_params["lr_enc"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seed_ades, seed_fdes, seed_maes = [], [], []
    sample_ades = []

    for s in SEEDS:
        set_seed(s)
        train_loader = make_dataloader(processed_dir, "train", cfg["train"]["batch_size"], 0, augment=True)
        val_loader = make_dataloader(processed_dir, "val", cfg["train"]["batch_size"], 0, augment=False)
        test_loader = make_dataloader(processed_dir, "test", cfg["train"]["batch_size"], 0, augment=False)

        model = build_model_from_trial_cfg(model_name, cfg).to(device)
        optimizer = build_optimizer(model_name, model, best_params["lr_enc"], lr_fus, cfg["train"]["weight_decay"])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
        criterion = nn.MSELoss()

        best_val = float("inf")
        best_state = None
        no_imp = 0
        for _ in range(50):
            run_epoch(model, train_loader, optimizer, criterion, device, train=True)
            vl = run_epoch(model, val_loader, optimizer, criterion, device, train=False)
            scheduler.step(vl["loss"])
            if vl["loss"] < best_val:
                best_val = vl["loss"]
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= 10:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()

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
        diff = preds - targets
        ade_vec = diff.norm(dim=-1).mean(dim=-1).numpy()
        fde = diff.norm(dim=-1)[:, -1].mean().item()
        mae = diff.abs().mean().item()

        seed_ades.append(float(ade_vec.mean()))
        seed_fdes.append(fde)
        seed_maes.append(mae)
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
        "seed_ades": seed_ades,
        "mean_sample_ade": mean_sample_ade.tolist(),
    }


def main(n_trials: int = 15):
    mlflow.set_experiment("multimodal-motion-forecasting-optuna")
    base_cfg = load_cfg()
    os.makedirs("reports/plots", exist_ok=True)

    studies = {}
    results = {"n_trials_per_model": n_trials, "models": {}}

    t0 = time.time()
    for m_name in MODELS:
        print(f"\n=== Optuna ({n_trials} essais) : {m_name} ===")
        study = optimize_model(m_name, base_cfg, n_trials=n_trials)
        studies[m_name] = study
        print(f"  Meilleur val ADE : {study.best_value:.4f} | params : {study.best_params}")

        test_eval = evaluate_best_on_test(m_name, study.best_params, base_cfg)
        print(
            f"  Test (5 graines) : ADE={test_eval['ade_mean']:.4f}±{test_eval['ade_std']:.4f} "
            f"[{test_eval['ade_ci95'][0]:.4f}, {test_eval['ade_ci95'][1]:.4f}] | "
            f"FDE={test_eval['fde_mean']:.4f}±{test_eval['fde_std']:.4f}"
        )

        # Importance des hyperparamètres
        try:
            imp = optuna.importance.get_param_importances(study)
        except Exception:
            imp = {}

        results["models"][m_name] = {
            "best_val_ade": float(study.best_value),
            "best_params": study.best_params,
            "param_importances": {k: float(v) for k, v in imp.items()},
            "n_pruned": sum(1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED),
            "test_eval": test_eval,
        }

    # --- Test de Wilcoxon post-optimisation ---
    best_uni = min(["unimodal_sensor", "unimodal_traj"], key=lambda m: results["models"][m]["test_eval"]["ade_mean"])
    fus_s = np.array(results["models"]["fusion"]["test_eval"]["mean_sample_ade"])
    uni_s = np.array(results["models"][best_uni]["test_eval"]["mean_sample_ade"])
    cat_s = np.array(results["models"]["concat"]["test_eval"]["mean_sample_ade"])
    results["post_opt_wilcoxon"] = {
        "best_unimodal": best_uni,
        f"fusion_vs_{best_uni}_sample": safe_wilcoxon(fus_s, uni_s),
        "fusion_vs_concat_sample": safe_wilcoxon(fus_s, cat_s),
    }
    results["elapsed_s"] = round(time.time() - t0, 2)

    # --- Graphique 1 : Historique Optuna ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for m_name, study in studies.items():
        vals = [t.value for t in study.trials if t.value is not None]
        best_so_far = np.minimum.accumulate(vals) if vals else []
        axes[0].plot(range(1, len(best_so_far) + 1), best_so_far, marker="o", label=m_name)
    axes[0].set_title("Historique d'optimisation Optuna (Val ADE)")
    axes[0].set_xlabel("Essai (non élagué)")
    axes[0].set_ylabel("Meilleur Val ADE (m)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Graphique 2 : Importance des hyperparamètres pour fusion
    fus_imp = results["models"]["fusion"]["param_importances"]
    if fus_imp:
        keys = list(fus_imp.keys())[::-1]
        vals = [fus_imp[k] for k in keys]
        axes[1].barh(keys, vals, color="tab:blue")
        axes[1].set_title("Importance des hyperparamètres (Fusion)")
        axes[1].set_xlabel("Importance relative")
        axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("reports/plots/optuna_summary.png", dpi=150)
    plt.close(fig)

    with open("reports/optuna_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\n✅ Sauvegardé : reports/optuna_results.json et reports/plots/optuna_summary.png")
    return results


if __name__ == "__main__":
    main()
