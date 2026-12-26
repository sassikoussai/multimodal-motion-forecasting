# Rapport Final — Prédiction de Trajectoire Multimodale sur NuScenes (DataOps, Modélisation, XAI et Déploiement MLOps)

**Université SESAME — Module Deep Learning — Projet en binôme — A.U. 2026-2027**  
**Auteur :** Sassi Koussai  
**Date de remise :** 04/01/2027  
**Dépôt Git :** https://github.com/sassikoussai/multimodal-motion-forecasting (tag `v1.0`)

---

## 1. Introduction : problème, enjeux et intérêt de la multimodalité

La prédiction de trajectoire des véhicules autonomes consiste à anticiper les positions futures d'un véhicule sur un horizon de plusieurs secondes à partir de son état passé. Ce problème est au cœur de la planification de mouvement et de la sécurité routière : une erreur de quelques mètres à 3 secondes peut compromettre une manœuvre de freinage ou d'évitement.

L'approche **multimodale** permet d'exploiter plusieurs sources d'information complémentaires :
- La **dynamique inertielle et cinématique** issue du bus CAN (`sensor` : vitesse $v_x, v_y$, accélération $a_x, a_y$, taux de lacet $\dot{\psi}$, position relative) qui capte les intentions instantanées (freinage, accélération, amorce de virage).
- La **géométrie de la trajectoire passée** (`trajectory` : positions $(x, y)$ historiques dans le repère du véhicule) qui décrit la courbure récente du chemin suivi.

À travers six tâches successives (T1 à T6), ce projet construit un système complet et reproductible allant de l'ingestion des données brutes NuScenes jusqu'au déploiement conteneurisé d'une API FastAPI surveillée en production avec boucle de réentraînement automatisée.

---

## 2. Données : sources, collecte, préparation et Data Card (T1–T2)

### 2.1 Source et alignement temporel

Le jeu de données utilisé est **NuScenes `v1.0-mini`** (Motional), composé de 10 scènes urbaines enregistrées à Boston et Singapour. Le pipeline d'ingestion (`src/ingestion/nuscenes.py`) extrait l'archive `v1.0-mini.tgz`, charge les tables JSON NuScenes et synchronise les signaux asynchrones du bus CAN sur les timestamps de la caméra frontale (`CAM_FRONT`) à une fréquence cible de **10 Hz**.

### 2.2 Fenêtrage, nettoyage et découpage

Dans `src/alignment/windowing.py` et `src/preprocessing/utils.py`, chaque fenêtre valide comprend :
- **Historique :** $2{,}0\text{ s} \times 10\text{ Hz} = 20$ pas de temps (`sens.npy` de forme `(N, 20, 7)`).
- **Futur (cible) :** $3{,}0\text{ s} \times 10\text{ Hz} = 30$ pas de temps (`fut.npy` de forme `(N, 30, 2)`).
- **Règles de qualité :** exclusion de 98 fenêtres hors plage CAN, rejet des coupures CAN $> 0{,}2\text{ s}$, filtrage des vitesses $> 40\text{ m/s}$ et accélérations $> 15\text{ m/s}^2$.

Au total, **296 fenêtres réelles** sont conservées (`71` quasi-stationnaires). Le découpage est effectué **par scène** (`VAL_SCENES = [scene-1077, scene-1094]`) afin d'éviter toute fuite temporelle : **236** échantillons en entraînement, **48** en validation et **12** en test. La normalisation Z-score (`norm.json`) est calculée uniquement sur l'ensemble d'entraînement. *(Voir `docs/data_card.md` en annexe.)*

---

## 3. Architecture DataOps / MLOps du système complet (T3, T6)

Le système repose sur une chaîne automatisée et traçable de bout en bout :

```
Collecte NuScenes (T1-T2)
  └─► Pipeline DVC (13 stages : extract -> windowing -> train -> evaluate -> optuna -> ablation -> robustness -> explain -> select_final)
        └─► MLflow Tracking & Model Registry (MotionForecastCrossAttention@champion)
              └─► Export TorchScript + FastAPI + Streamlit (Docker Compose)
                    └─► Surveillance (Prometheus + Grafana + Drift KS/Wasserstein)
                          └─► Boucle de réentraînement (Challenger vs Champion -> Promotion)
```

- **Versionnement des données et pipelines :** DVC (`dvc.yaml`, `.dvc/config`) garantit qu'un tiers peut reproduire l'ensemble des expériences avec `dvc repro`.
- **Intégration continue (CI/CD) :** `.github/workflows/ci.yml` exécute `ruff`, les tests unitaires, un *smoke test* d'entraînement des 4 modèles, la construction de l'image Docker, des tests HTTP réels (`/health`, `/predict`) sur le conteneur et la publication vers GitHub Container Registry (GHCR) sur tag `v*`.

---

## 4. État de l'art de la fusion et choix de l'approche (T3)

Trois grandes familles de fusion multimodale ont été comparées :
1. **Fusion précoce (Early) :** concaténation brute des signaux avant encodage, sensible aux différences d'échelle et de fréquence.
2. **Fusion tardive (Late) :** moyenne des prédictions de modèles unimodaux indépendants, simple mais incapable de modéliser les interactions fines entre modalités.
3. **Fusion intermédiaire par Cross-Attention :** chaque modalité est encodée dans un espace latent commun (`embed_dim`), puis interroge l'autre modalité via un mécanisme d'attention multi-tête ($Q, K, V$).

La **Cross-Attention bidirectionnelle** a été retenue en Tâche 3 pour sa capacité à pondérer dynamiquement la contribution des capteurs et de la trajectoire passée tout en supportant nativement les modalités manquantes via un masquage et un *modality dropout*.

---

## 5. Modèles, entraînement et premiers résultats (T4)

### 5.1 Architecture modulaire (`src/models/`)

- **`SensorEncoder` (`CNN 1D`) :** deux convolutions 1D (`7 -> 64 -> 128`) + `AdaptiveAvgPool1d` + projection linéaire vers `embed_dim`.
- **`TrajEncoder` (`MLP`) :** aplatissement `(20, 2) -> 40` puis deux couches linéaires vers `embed_dim`.
- **`CrossAttentionFusion` :** deux modules `nn.MultiheadAttention` (`sensor -> traj` et `traj -> sensor`) avec connexions résiduelles, `LayerNorm` et projection finale.
- **`RegressionHead` :** MLP prédisant `(30, 2)` coordonnées futures.

### 5.2 Baselines et suivi MLflow

Trois baselines (`unimodal_sensor`, `unimodal_traj`, `concat`) et le modèle retenu (`fusion`) sont entraînés avec le même protocole (`AdamW`, `ReduceLROnPlateau`, `grad_clip=1.0`, *early stopping* patience 10, `MSELoss`) et tracés dans MLflow (`mlflow.db`) avec le commit Git et les artefacts. Les 7 tests unitaires de `tests/test_model.py` (dimensions, modalités manquantes, sur-apprentissage sur un batch, reproductibilité CPU) passent intégralement.

---

## 6. Évaluation approfondie, optimisation et explicabilité (T5)

### 6.1 Protocole rigoureux (5 graines, Bootstrap, Wilcoxon)

Sur les vraies données NuScenes (5 graines `[42, 0, 1, 2, 3]`), avant optimisation :
- `unimodal_sensor` : `ADE = 1.1170 ± 0.2008 m` (IC 95 % `[0.7229, 1.5989]`)
- `unimodal_traj` : `ADE = 2.1921 ± 0.0870 m`
- `concat` : `ADE = 1.1414 ± 0.1444 m` (`FDE = 2.0681 ± 0.2116 m`)
- `fusion` : `ADE = 1.6709 ± 0.2436 m` (test de Wilcoxon par échantillon vs `concat` : `p = 0.0269`).

### 6.2 Optimisation Optuna (TPE + MedianPruner)

Avec un budget équitable de **15 essais Optuna par modèle** (évalués uniquement sur la validation) :
- `unimodal_traj` passe de `2.19 m → 1.3809 ± 0.5211 m`.
- `fusion` passe de `1.67 m → 1.3822 ± 0.1302 m` (variance divisée par ~2) grâce à une capacité plus compacte (`embed_dim=64`, `heads=2`, `lr_enc=2.36e-4`, `lr_fus=4.33e-3`, `modality_dropout=0.2`).
- `concat` atteint `1.1634 ± 0.2001 m`.

### 6.3 Ablations, robustesse et XAI

- **Ablations (5 graines) :** retirer `modality_dropout` dégrade l'ADE de `+0.1977 m` (`1.58 m`) et figer les encodeurs le dégrade de `+0.4660 m` (`1.85 m`).
- **Robustesse :** lorsque `trajectory` est absente à 100 %, l'ADE de `fusion` ne passe que de `1.370 m → 1.613 m`. En cas de conflit volontaire entre modalités (`sensor[i]` + `traj[j]`), le modèle détecte l'incohérence (`+0.40 m`) et suit prioritairement `sensor`.
- **Explicabilité (XAI) :** les **valeurs de Shapley exactes** confirment la contribution des deux modalités (`sensor = +4.478 m`, `trajectory = +3.151 m`). **Integrated Gradients** identifie `vx` (`182.3`) et `rel_x` (`107.3`) comme variables dominantes. Le **test de fidélité** montre qu'un masquage des 20 % d'entrées les plus importantes selon IG dégrade l'ADE à `4.771 m` contre `1.440 m` pour un masquage aléatoire.

---

## 7. Déploiement, monitoring et boucle de réentraînement (T6)

### 7.1 Packaging et cohérence train/inférence

`src/serving/export.py` charge le modèle depuis **MLflow Model Registry** (`models:/MotionForecastCrossAttention@champion`), lie sa version au commit Git et au hash MD5 des données, puis l'exporte en **TorchScript** (`models/model_final.ts`). Les tests de `tests/test_packaging.py` vérifient un écart maximal de **`0.0`** entre PyTorch et TorchScript ainsi que la stricte identité du prétraitement (`src/serving/preprocess.py` vs `MultimodalDataset`).

### 7.2 API FastAPI et interface de démonstration

L'API (`src/api/app.py`) expose `POST /predict`, `POST /explain`, `GET /health`, `GET /model-info` et `GET /metrics` (Prometheus) avec validation Pydantic stricte. Les **8 tests HTTP réels** (`tests/test_api.py`) passent avec une latence **`p50 = 10.28 ms`**, **`p95 = 29.07 ms`** et un débit de **`75.0 req/s`**. Une maquette Figma dédiée (`MotionForecast Multimodal UI`) a guidé le développement de l'interface **Streamlit** (`src/ui/demo.py`) permettant de tester interactivement les prédictions, le masquage d'une modalité et les explications XAI.

### 7.3 Conteneurisation, surveillance et réentraînement

- **Docker & Compose :** un `Dockerfile` multi-étapes (utilisateur non-root `appuser`, PyTorch CPU) et `docker-compose.yml` orchestrent l'API, Streamlit, MLflow, Prometheus (`monitoring/prometheus.yml`) et Grafana.
- **Surveillance de dérive (`src/monitoring/drift.py`) :** un flux de production en 4 phases avec dérive progressive sur `vx` et augmentation des modalités manquantes (`5 % → 45 %`) déclenche des alertes automatiques dès franchissement des seuils (`ks_p_value < 0.05` ou `missing_rate > 25 %`).
- **Boucle Challenger vs Champion (`src/retrain.py`) :** le réentraînement produit un candidat Challenger (`ADE = 1.3520 m`) qui surpasse le Champion `v1` (`ADE = 1.3701 m`) et est automatiquement promu **`@champion` (`v2`)** dans le registre MLflow.

---

## 8. IA responsable : risques, biais et données personnelles

- **Risques et usages abusifs :** le modèle repose uniquement sur le bus CAN sans caméra ni LiDAR ; il est strictement destiné au prototypage et ne doit pas piloter un véhicule réel sans redondance perceptuelle.
- **Protection des données :** conformité avec la **loi organique tunisienne n° 2004-63 du 27 juillet 2004** et le **RGPD** — aucune donnée brute, image, visage ou identifiant n'est traité ni conservé ; les journaux d'inférence (`reports/inference_log.jsonl`) ne stockent que des moyennes statistiques anonymisées.

---

## 9. Bilan critique, limites et perspectives

Ce projet a démontré la faisabilité d'une chaîne MLOps multimodale complète, reproductible et surveillée. La principale limite reste la taille restreinte de `NuScenes v1.0-mini` (296 fenêtres, 12 en test), qui avantage les architectures simples (`concat`) face à la Cross-Attention en moyenne pure, bien que cette dernière offre la meilleure stabilité inter-graines (`±0.130 m`). En perspective, l'intégration d'un encodeur visuel léger sur `CAM_FRONT` et le passage à `NuScenes full` permettraient d'exploiter pleinement la puissance de la Cross-Attention.

---

## Annexes

- **Model Card :** [docs/model_card.md](docs/model_card.md)
- **Data Card :** [docs/data_card.md](docs/data_card.md)
- **Guide de reproduction :** [README.md](../README.md)
- **Références :** Sculley et al. (2015), Breck et al. (2017), Kreuzberger et al. (2023), Akiba et al. (Optuna, 2019), Sundararajan et al. (Integrated Gradients, 2017), Mitchell et al. (Model Cards, 2019), Loi organique tunisienne n° 2004-63 (2004).
