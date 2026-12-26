# Model Card — MotionForecastCrossAttention (Tâche 5)

**Nom du modèle :** `MotionForecastCrossAttention` (modèle `fusion`)  
**Version :** 1.0 (optimisée Optuna, enregistrée dans MLflow Model Registry)  
**Tâche :** Prédiction de trajectoire future multimodale sur 3 s (30 pas à 10 Hz)  
**Auteur :** Sassi Koussai — Université SESAME (A.U. 2026-2027)

---

## 1. Usage prévu

- **Cas d'usage :** Prédiction de la trajectoire future `(30, 2)` en coordonnées `(x, y)` dans le repère du véhicule à partir de 2 s d'historique de conduite (`sensor` + `trajectory`).
- **Utilisateurs cibles :** Pipeline de recherche/prototypage et API de démonstration (Tâche 6).
- **Hors périmètre :** Conduite autonome réelle en production sans capteurs vision/LiDAR supplémentaires et sans validation sur un jeu de données plus large que `v1.0-mini`.

---

## 2. Architecture et configuration retenue

- **Encodeur `sensor`** : CNN 1D (`Conv1d` × 2 + `AdaptiveAvgPool1d` + `Linear`) sur `(20, 7)` → `embed_dim = 64`
- **Encodeur `trajectory`** : MLP (`Linear` × 2) sur `(20, 2)` → `embed_dim = 64`
- **Fusion** : `CrossAttentionFusion` bidirectionnelle (`heads = 2`, `dim = 128`, `dropout = 0.05`)
- **Régularisation** : `modality_dropout = 0.2`, `weight_decay = 7.15e-5`
- **Tête** : MLP `RegressionHead` → `(30, 2)`
- **Paramètres :** 115 452 (taille sur disque : **0,450 MB**)

---

## 3. Données d'entraînement et d'évaluation

- **Jeu de données :** NuScenes `v1.0-mini` (données CAN-bus alignées sur les timestamps `CAM_FRONT` à 10 Hz).
- **Découpage (sans fuite entre scènes) :** 296 fenêtres au total → **236** train, **48** validation, **12** test (`VAL_SCENES = [scene-1077, scene-1094]`).
- **Prétraitement :** Normalisation Z-score calculée sur le train (`norm.json`).

---

## 4. Performances quantitatives (5 graines)

| Modèle | ADE Test (moy. ± é.-t.) | IC 95 % Bootstrap | FDE Test (moy. ± é.-t.) | Latence CPU p50 / p95 | Taille |
|---|---|---|---|---|---|
| `unimodal_sensor` | 1.2519 ± 0.2106 m | [0.8713, 1.6939] | 2.2686 ± 0.4022 m | 0.308 / 0.645 ms | 0.259 MB |
| `unimodal_traj` | 1.3809 ± 0.5211 m | [0.9653, 1.8729] | 3.3203 ± 1.2010 m | 0.139 / 0.209 ms | 0.138 MB |
| `concat` | **1.1634 ± 0.2001 m** | [0.8759, 1.4827] | **2.6133 ± 0.5203 m** | 0.429 / 0.731 ms | 1.587 MB |
| **`fusion` (retenu)** | **1.3822 ± 0.1302 m** | [1.0779, 1.7443] | 2.6669 ± 0.5814 m | **1.183 / 2.128 ms** | **0.450 MB** |

---

## 5. Robustesse et explicabilité

- **Modalités manquantes :** Grâce à `modality_dropout = 0.2`, la perte de `trajectory` (100 %) n'augmente l'ADE que de `1.37 m → 1.61 m`. La perte totale de `sensor` dégrade davantage (`1.37 m → 2.94 m`).
- **Bruit gaussien :** Stable jusqu'à `σ = 1.0` sur les deux modalités (`~1.30–1.46 m`).
- **Incohérence inter-modale :** Le modèle suit prioritairement `sensor` et détecte le conflit (`+0.40 m`).
- **Explicabilité (Shapley & IG) :** Contributions Shapley positives pour `sensor` (`4.48 m`) et `trajectory` (`3.15 m`) ; canaux les plus influents : `vx`, `rel_x`, `ay`, `ax`.

---

## 6. Limites connues, risques et biais

1. **Petit jeu de données :** `v1.0-mini` ne fournit que 296 fenêtres (12 en test), ce qui explique que `concat` surpasse légèrement la Cross-Attention en ADE moyen et que les intervalles de confiance restent larges.
2. **Sous-groupes :** Toutes les 12 fenêtres de test sont en mouvement (`moving`), aucune quasi-stationnaire n'étant présente dans le sous-split test.
3. **Absence de perception visuelle :** Le modèle n'exploite pas les pixels caméra ni les autres usagers de la route (piétons, feux), il suppose donc que la dynamique CAN-bus passée suffit à anticiper les 3 prochaines secondes.

---

## 7. Conditions de déploiement, surveillance et IA responsable (Tâche 6)

- **Packaging & Registre :** Exporté en TorchScript (`models/model_final.ts`, non-régression `0.0` d'écart) et chargé depuis **MLflow Model Registry** (`MotionForecastCrossAttention@champion`, promu en `v2` avec `ADE = 1.3520 m` lors du réentraînement).
- **Service API & Conteneur :** FastAPI (`POST /predict`, `POST /explain`, `GET /health`, `GET /model-info`, `GET /metrics`) dans un conteneur Docker multi-étapes non-root (`p50 = 10.28 ms`, `75 req/s`).
- **Surveillance :** Prometheus + Grafana (requêtes, erreurs, latence, modalités manquantes) et détection de dérive par test KS / distance de Wasserstein (`src/monitoring/drift.py`).
- **Usages abusifs et risques :** Ne doit **jamais** être utilisé pour le contrôle autonome réel d'un véhicule sans redondance capteurs (vision/LiDAR/radar) ni validation sur un dataset complet.
- **Protection des données :** Conformité à la **loi organique tunisienne n° 2004-63** et au **RGPD** — aucune donnée brute ou personnelle n'est journalisée ; seuls des résumés statistiques anonymisés sont conservés.
