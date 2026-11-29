"""
src/evaluate.py
---------------
Évaluation finale de tous les modèles entraînés sur le test set.
Produit reports/metrics.json (lu par DVC comme métrique).

Usage :
    python -m src.evaluate
"""
import json
import math
import os
import torch
import yaml

from src.data.dataset import make_dataloader
from src.train import build_model, set_seed, load_cfg, compute_metrics


MODELS = ["unimodal_sensor", "unimodal_traj", "concat", "fusion"]


def evaluate_all(
    models_dir: str = "models",
    processed_dir: str = "data/processed",
    reports_dir: str = "reports",
    batch_size: int = 64,
):
    cfg = load_cfg()
    seed = cfg.get("train", {}).get("seed", 42)
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_loader = make_dataloader(
        processed_dir, split="test",
        batch_size=batch_size, num_workers=0, augment=False
    )

    results = {}
    criterion = torch.nn.MSELoss()

    for model_name in MODELS:
        ckpt_path = os.path.join(models_dir, f"model_{model_name}.pt")
        if not os.path.exists(ckpt_path):
            print(f"[SKIP] {model_name} — checkpoint introuvable ({ckpt_path})")
            continue

        print(f"Évaluation : {model_name} ...", end=" ", flush=True)
        ckpt = torch.load(ckpt_path, map_location=device)
        model = build_model(model_name, cfg).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        n_params = sum(p.numel() for p in model.parameters())
        all_pred, all_target = [], []
        total_loss = 0.0

        with torch.no_grad():
            for batch in test_loader:
                inputs = {m: t.to(device) for m, t in batch["inputs"].items()}
                mask   = batch["mask"]
                y      = batch["y"].to(device)
                pred   = model({"inputs": inputs, "mask": mask})
                h = min(pred.shape[1], y.shape[1])
                total_loss += criterion(pred[:, :h], y[:, :h]).item() * y.size(0)
                all_pred.append(pred[:, :h].cpu())
                all_target.append(y[:, :h].cpu())

        preds   = torch.cat(all_pred)
        targets = torch.cat(all_target)
        metrics = compute_metrics(preds, targets)
        metrics["loss"]     = total_loss / max(len(test_loader.dataset), 1)
        metrics["n_params"] = n_params
        results[model_name] = metrics
        print(f"MAE={metrics['mae']:.4f} | ADE={metrics['ade']:.4f} | FDE={metrics['fde']:.4f}")

    # Sauvegarde
    os.makedirs(reports_dir, exist_ok=True)
    out_path = os.path.join(reports_dir, "metrics.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n✅ Métriques sauvegardées : {out_path}")

    # Tableau comparatif
    print("\n--- Tableau comparatif ---")
    print(f"{'Modèle':<22} {'MAE':>8} {'RMSE':>8} {'ADE':>8} {'FDE':>8} {'#params':>10}")
    print("-" * 68)
    for name, m in results.items():
        print(f"{name:<22} {m['mae']:>8.4f} {m['rmse']:>8.4f} "
              f"{m['ade']:>8.4f} {m['fde']:>8.4f} {m['n_params']:>10,}")

    return results


if __name__ == "__main__":
    evaluate_all()
