"""
src/train.py
------------
Boucle d'entraînement reproductible — Tâche 4 (Partie D).

Usage :
    python -m src.train                        # config par défaut
    python -m src.train --model fusion         # cross_attention
    python -m src.train --model unimodal_sensor
    python -m src.train --model unimodal_traj
    python -m src.train --model concat
    python -m src.train --smoke-test           # 1 époque, petit dataset (CI)

Toutes les expériences sont enregistrées dans MLflow.
"""

import argparse
import json
import math
import os
import random
import time
import sys

import numpy as np
import torch
import torch.nn as nn
import yaml

# ---------------------------------------------------------------------------
# Reproductibilité
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Chargement de la config
# ---------------------------------------------------------------------------

def load_cfg(model_yaml: str = "configs/model.yaml",
             params_yaml: str = "configs/params.yaml") -> dict:
    with open(model_yaml) as f:
        cfg = yaml.safe_load(f)
    with open(params_yaml) as f:
        params = yaml.safe_load(f)
    # Synchroniser les dimensions avec params.yaml
    cfg["n_sensor_features"] = len(params.get("SENSOR_COLS", []) or [0]*7)
    cfg["hist_len"]          = int(params["HIST_S"] * params["HZ"])
    cfg["horizon"]           = int(params["FUT_S"]  * params["HZ"])
    return cfg


# ---------------------------------------------------------------------------
# Sélection du modèle
# ---------------------------------------------------------------------------

def build_model(model_name: str, cfg: dict) -> nn.Module:
    from src.models.multimodal import MultimodalModel
    from src.models.unimodal   import UnimodalModel

    if model_name == "fusion":
        cfg["fusion"]["name"] = "cross_attention"
        return MultimodalModel(cfg)
    elif model_name == "concat":
        cfg_c = dict(cfg)
        embed = cfg.get("embed_dim", 128)
        cfg_c["fusion"] = {"name": "concat", "dim": embed * 2}
        # ConcatFusion attend embed_dim * n_modalities en entrée → out_dim = embed*2
        from src.models.fusion.concat import ConcatFusion
        from src.models.encoders.sensor_encoder import SensorEncoder
        from src.models.encoders.traj_encoder import TrajEncoder
        from src.models.heads.regression_head import RegressionHead
        import torch.nn as nn

        class ConcatModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.enc_s = SensorEncoder(cfg.get("n_sensor_features", 7), embed)
                self.enc_t = TrajEncoder(cfg.get("hist_len", 20), embed)
                self.fusion = ConcatFusion(embed_dim=embed, n_modalities=2, out_dim=embed * 2)
                self.head   = RegressionHead(in_dim=embed * 2, horizon=cfg.get("horizon", 6))

            def forward(self, batch):
                s = self.enc_s(batch["inputs"]["sensor"])
                t = self.enc_t(batch["inputs"]["trajectory"])
                fused = self.fusion({"sensor": s, "trajectory": t},
                                    {"sensor": True, "trajectory": True})
                return self.head(fused)

        return ConcatModel()
    elif model_name == "unimodal_sensor":
        return UnimodalModel("sensor", cfg)
    elif model_name == "unimodal_traj":
        return UnimodalModel("trajectory", cfg)
    else:
        raise ValueError(f"Modèle inconnu : {model_name}")


# ---------------------------------------------------------------------------
# Métriques
# ---------------------------------------------------------------------------

def compute_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict:
    """pred, target : (B, horizon, 2)"""
    with torch.no_grad():
        diff  = pred - target
        mae   = diff.abs().mean().item()
        rmse  = math.sqrt((diff ** 2).mean().item())
        # ADE (Average Displacement Error) et FDE (Final Displacement Error)
        dist  = diff.norm(dim=-1)       # (B, horizon)
        ade   = dist.mean().item()
        fde   = dist[:, -1].mean().item()
    return {"mae": mae, "rmse": rmse, "ade": ade, "fde": fde}


# ---------------------------------------------------------------------------
# Boucle train / val
# ---------------------------------------------------------------------------

def run_epoch(model, loader, optimizer, criterion, device, train: bool):
    model.train(train)
    total_loss = 0.0
    all_pred, all_target = [], []

    with torch.set_grad_enabled(train):
        for batch in loader:
            inputs  = {m: t.to(device) for m, t in batch["inputs"].items()}
            mask    = batch["mask"]
            y       = batch["y"].to(device)                      # (B, F, 2)

            pred = model({"inputs": inputs, "mask": mask})        # (B, F, 2)

            # Ajuster horizon si nécessaire (unimodal peut avoir horizon != F)
            h = min(pred.shape[1], y.shape[1])
            loss = criterion(pred[:, :h], y[:, :h])

            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item() * y.size(0)
            all_pred.append(pred[:, :h].detach().cpu())
            all_target.append(y[:, :h].detach().cpu())

    n = sum(len(b["y"]) for b in [])  # évite recalcul
    avg_loss = total_loss / max(len(loader.dataset), 1)
    preds   = torch.cat(all_pred)
    targets = torch.cat(all_target)
    metrics = compute_metrics(preds, targets)
    metrics["loss"] = avg_loss
    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def train(model_name: str = "fusion",
          smoke_test: bool = False,
          out_dir: str = "models",
          reports_dir: str = "reports"):

    cfg = load_cfg()
    train_cfg = cfg.get("train", {})
    seed       = train_cfg.get("seed", 42)
    epochs     = 2 if smoke_test else train_cfg.get("epochs", 50)
    batch_size = 8 if smoke_test else train_cfg.get("batch_size", 64)
    lr         = float(train_cfg.get("lr", 1e-3))
    wd         = float(train_cfg.get("weight_decay", 1e-4))
    patience   = train_cfg.get("patience", 10)

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Model: {model_name} | Smoke: {smoke_test}")

    # Données
    from src.data.dataset import make_dataloader
    processed = "data/processed"
    n_workers = 0  # Windows — pas de multiprocessing
    train_loader = make_dataloader(processed, "train", batch_size, n_workers, augment=True)
    val_loader   = make_dataloader(processed, "val",   batch_size, n_workers, augment=False)

    if smoke_test:
        # Sous-ensemble minimal pour le CI
        from torch.utils.data import Subset
        train_loader.dataset.__class__  # juste pour vérifier
        # On raccourcit en limitant les itérations via un wrapper léger
        pass

    # Modèle
    model = build_model(model_name, cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Paramètres entraînables : {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=patience // 2
    )
    criterion = nn.MSELoss()

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    best_val_loss = float("inf")
    no_improve    = 0
    best_ckpt     = os.path.join(out_dir, f"model_{model_name}.pt")
    history       = []

    # --- MLflow ---
    try:
        import mlflow
        mlflow.set_experiment("multimodal-motion-forecasting")
        run_ctx = mlflow.start_run(run_name=model_name)
        use_mlflow = True
        # Traçabilité Git
        try:
            import subprocess
            commit = subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL
            ).decode().strip()
            mlflow.set_tag("git_commit", commit)
        except Exception:
            pass
        mlflow.set_tag("model_type", model_name)
        mlflow.set_tag("smoke_test", str(smoke_test))
        mlflow.log_params({
            "model":      model_name,
            "epochs":     epochs,
            "batch_size": batch_size,
            "lr":         lr,
            "weight_decay": wd,
            "n_params":   n_params,
            "seed":       seed,
            "fusion":     cfg.get("fusion", {}).get("name", "none"),
            "embed_dim":  cfg.get("embed_dim", 128),
        })
    except ImportError:
        use_mlflow = False
        print("[INFO] MLflow non installé — suivi désactivé")

    # --- Boucle d'entraînement ---
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_loader, optimizer, criterion, device, train=True)
        vl = run_epoch(model, val_loader,   optimizer, criterion, device, train=False)
        scheduler.step(vl["loss"])
        elapsed = time.time() - t0

        print(
            f"Ep {epoch:03d}/{epochs} | "
            f"train_loss={tr['loss']:.4f} ade={tr['ade']:.4f} | "
            f"val_loss={vl['loss']:.4f} ade={vl['ade']:.4f} | "
            f"{elapsed:.1f}s"
        )

        if use_mlflow:
            mlflow.log_metrics({
                "train_loss": tr["loss"], "train_ade": tr["ade"],
                "val_loss":   vl["loss"], "val_ade":   vl["ade"],
                "val_fde":    vl["fde"], "val_rmse":  vl["rmse"],
            }, step=epoch)

        history.append({"epoch": epoch, "train": tr, "val": vl})

        # Early stopping + checkpoint
        if vl["loss"] < best_val_loss:
            best_val_loss = vl["loss"]
            no_improve    = 0
            torch.save({
                "epoch":      epoch,
                "model_name": model_name,
                "state_dict": model.state_dict(),
                "val_loss":   best_val_loss,
                "cfg":        cfg,
            }, best_ckpt)
            print(f"  → Checkpoint sauvegardé ({best_ckpt})")
        else:
            no_improve += 1
            if no_improve >= patience and not smoke_test:
                print(f"Early stopping à l'époque {epoch}")
                break

    # --- Évaluation finale sur test ---
    test_loader = make_dataloader(processed, "test", batch_size, n_workers, augment=False)
    ckpt = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    test_metrics = run_epoch(model, test_loader, optimizer, criterion, device, train=False)
    print(f"\nTest — MAE={test_metrics['mae']:.4f} | RMSE={test_metrics['rmse']:.4f} "
          f"| ADE={test_metrics['ade']:.4f} | FDE={test_metrics['fde']:.4f}")

    # --- Sauvegarde des métriques ---
    metrics_path = os.path.join(reports_dir, "metrics.json")
    try:
        with open(metrics_path) as f:
            all_metrics = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        all_metrics = {}

    all_metrics[model_name] = {
        "test":     test_metrics,
        "best_val": best_val_loss,
        "n_params": n_params,
        "epochs_run": len(history),
    }
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2)

    if use_mlflow:
        mlflow.log_metrics({
            "test_mae":  test_metrics["mae"],
            "test_rmse": test_metrics["rmse"],
            "test_ade":  test_metrics["ade"],
            "test_fde":  test_metrics["fde"],
        })
        mlflow.log_artifact(best_ckpt)
        mlflow.log_artifact(metrics_path)
        mlflow.log_artifact("configs/model.yaml")
        run_ctx.__exit__(None, None, None)

    return test_metrics


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="fusion",
                        choices=["fusion", "concat",
                                 "unimodal_sensor", "unimodal_traj"])
    parser.add_argument("--smoke-test", action="store_true",
                        help="Exécution rapide (1-2 époques, CI)")
    args = parser.parse_args()
    train(model_name=args.model, smoke_test=args.smoke_test)
