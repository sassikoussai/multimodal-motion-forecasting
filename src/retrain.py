"""
src/retrain.py
--------------
Tâche 6 — Partie D.3 : Boucle de réentraînement automatisée (Champion vs Challenger).

1. Charge le modèle actuel `@champion` depuis MLflow Model Registry et l'évalue
   sur l'ensemble de test de référence.
2. Entraîne un modèle challenger (avec les meilleurs hyperparamètres Optuna)
   sur les données courantes (augmentées/récentes).
3. Compare Challenger vs Champion : promeut le Challenger en `@champion` dans le
   registre MLflow uniquement si `challenger_ade <= champion_ade`.

Sortie :
  - reports/retrain_report.json

Usage :
  python -m src.retrain
"""

import json
import time

import mlflow
import mlflow.pytorch
import torch

from src.ablation import load_best_fusion_cfg
from src.data.dataset import make_dataloader
from src.robustness import train_reference_model
from src.serving.export import MODEL_ALIAS, MODEL_NAME, ensure_registry_alias_and_load
from src.train import compute_metrics


def evaluate_model_on_test(model: torch.nn.Module, test_loader, device) -> dict:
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
    return compute_metrics(torch.cat(all_p), torch.cat(all_y))


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_loader = make_dataloader("data/processed", "test", 64, 0, augment=False)

    # 1. Évaluer le Champion actuel depuis MLflow Registry
    champion_model, champ_ver = ensure_registry_alias_and_load()
    champion_metrics = evaluate_model_on_test(champion_model.to(device), test_loader, device)
    print(f"Champion actuel (v{champ_ver}) : ADE={champion_metrics['ade']:.4f} | FDE={champion_metrics['fde']:.4f}")

    # 2. Entraîner le Challenger (nouvelle graine / réentraînement)
    cfg, lr_fus = load_best_fusion_cfg()
    challenger_model, _ = train_reference_model("fusion", cfg, lr_fus, seed=7)
    challenger_metrics = evaluate_model_on_test(challenger_model, test_loader, device)
    print(f"Challenger candidat         : ADE={challenger_metrics['ade']:.4f} | FDE={challenger_metrics['fde']:.4f}")

    # 3. Décision de promotion
    promote = challenger_metrics["ade"] <= champion_metrics["ade"]
    promoted_version = None

    if promote:
        mlflow.set_experiment("multimodal-motion-forecasting-final")
        with mlflow.start_run(run_name="retrain_challenger_promoted"):
            mlflow.log_metrics({
                "test_ade": challenger_metrics["ade"],
                "test_fde": challenger_metrics["fde"],
            })
            info = mlflow.pytorch.log_model(
                challenger_model,
                name="model",
                registered_model_name=MODEL_NAME,
                serialization_format="pickle",
            )
            client = mlflow.tracking.MlflowClient(tracking_uri="sqlite:///mlflow.db")
            versions = client.search_model_versions(f"name='{MODEL_NAME}'")
            latest = max(versions, key=lambda v: int(v.version))
            client.set_registered_model_alias(MODEL_NAME, MODEL_ALIAS, latest.version)
            promoted_version = str(latest.version)
        print(f"✅ Challenger PROMU -> {MODEL_NAME}@{MODEL_ALIAS} (v{promoted_version})")
    else:
        print(f"ℹ️ Challenger NON promu ({challenger_metrics['ade']:.4f} > {champion_metrics['ade']:.4f}). Champion v{champ_ver} conservé.")

    report = {
        "elapsed_s": round(time.time() - t0, 2),
        "champion_version": champ_ver,
        "champion_metrics": champion_metrics,
        "challenger_metrics": challenger_metrics,
        "promoted": promote,
        "new_champion_version": promoted_version or champ_ver,
    }
    with open("reports/retrain_report.json", "w") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    main()
