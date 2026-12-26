# Multimodal Motion Forecasting — NuScenes (MLOps End-to-End)

Projet de Deep Learning multimodal (Université SESAME — A.U. 2026-2027) couvrant le cycle complet **DataOps → Modélisation → Évaluation/XAI → Déploiement → Monitoring & Réentraînement**.

---

## Architecture complète du système

```mermaid
flowchart LR
    A["NuScenes v1.0-mini\n(Collecte T1-T2)"] --> B["Pipeline DVC\nextract + windowing (T3)"]
    B --> C["Entraînement & Optuna\nBaselines + Cross-Attention\nMLflow Tracking (T4-T5)"]
    C --> D["MLflow Model Registry\n@champion + TorchScript (T6)"]
    D --> E["API FastAPI + UI Streamlit\nDocker Compose (T6)"]
    E --> F["Monitoring\nPrometheus + Grafana + Drift KS"]
    F -->|"Alerte dérive"| G["Réentraînement Challenger\nsrc/retrain.py"]
    G -->|"Promotion si meilleur"| D
```

---

## Reproduction complète (de zéro)

### 1. Environnement et données
```powershell
git clone https://github.com/sassikoussai/multimodal-motion-forecasting.git
cd multimodal-motion-forecasting
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

### 2. Pipeline DataOps + Entraînement + Évaluation (DVC)
```powershell
dvc repro
```
Ou étape par étape :
- Extraction & fenêtrage : `python -m src.pipeline --stage extract` puis `--stage windowing`
- Évaluation rigoureuse (5 graines, bootstrap, Wilcoxon) : `python -m src.eval_rigorous`
- Optimisation Optuna + MLflow : `python -m src.optimize`
- Ablations, Robustesse & XAI : `python -m src.ablation`, `python -m src.robustness`, `python -m src.explain`
- Sélection finale & registre MLflow : `python -m src.select_final`

### 3. Packaging, API & Interface de démonstration
```powershell
# Export TorchScript + alias @champion
python -m src.serving.export

# Lancer l'API FastAPI
uvicorn src.api.app:app --host 0.0.0.0 --port 8000

# Lancer l'interface Streamlit
streamlit run src/ui/demo.py --server.port 8501

# Lancer MLflow UI
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

### 4. Déploiement complet via Docker Compose
```powershell
docker compose up --build -d
```
Services exposés :
- **API FastAPI :** http://localhost:8000/docs
- **Interface Streamlit :** http://localhost:8501
- **MLflow UI :** http://localhost:5000
- **Prometheus :** http://localhost:9090
- **Grafana :** http://localhost:3000 (`admin` / `admin`)

### 5. Surveillance de dérive, réentraînement et tests
```powershell
# Simulation de dérive et seuils d'alerte
python -m src.monitoring.drift

# Boucle Challenger vs Champion
python -m src.retrain

# Suite complète de tests (modèle, packaging, API HTTP)
pytest tests/test_model.py tests/test_packaging.py tests/test_api.py -v
```

---

## Documentation
- [Data Card](docs/data_card.md)
- [Model Card](docs/model_card.md)
- [Rapport Tâche 3](docs/rapport_tache3.md) | [Rapport Tâche 4](docs/rapport_tache4.md) | [Rapport Tâche 5](docs/rapport_tache5.md) | [Rapport Final](docs/rapport_final.md)
