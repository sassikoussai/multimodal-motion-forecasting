# 🗺️ Tâche 4 — Plan d'exécution complet
**Module :** Deep Learning — Projet multimodal  
**Deadline :** 07/12/2026  
**Tag Git cible :** `task4`

---

## Vue d'ensemble

```mermaid
flowchart TD
    A["Étape 1\nStructure du code"] --> B["Étape 2\nDataset & DataLoader"]
    B --> C["Étape 3\nBaselines unimodales"]
    C --> D["Étape 4\nFusion cross-attention"]
    D --> E["Étape 5\nEntraînement reproductible"]
    E --> F["Étape 6\nMLflow tracking"]
    F --> G["Étape 7\nTests unitaires modèle"]
    G --> H["Étape 8\nDVC pipeline + CI"]
    H --> I["Étape 9\nRésultats & analyse"]
    I --> J["Étape 10\nRapport PDF + Git tag4"]
```

---

## Étape 1 — Structure du code (arborescence)

> [!IMPORTANT]
> À faire en premier — toutes les étapes suivantes dépendent de cette structure.

Créer l'arborescence suivante dans `src/` :

```
src/
├── models/
│   ├── encoders/
│   │   ├── __init__.py
│   │   ├── sensor_encoder.py        # CNN 1D / GRU pour les séries temporelles NuScenes
│   │   └── traj_encoder.py          # MLP pour les coordonnées passées
│   ├── fusion/
│   │   ├── __init__.py
│   │   ├── concat.py                # Fusion simple (concaténation)
│   │   └── cross_attention.py       # Fusion retenue (Tâche 3)
│   ├── heads/
│   │   ├── __init__.py
│   │   └── regression_head.py       # Tête de prédiction de trajectoire
│   └── multimodal.py               # Assemblage encodeurs + fusion + tête
├── data/
│   ├── __init__.py
│   └── dataset.py                  # MultimodalDataset (PyTorch)
├── features.py                     # Cache embeddings (optionnel)
├── train.py                        # Boucle d'entraînement principale
└── evaluate.py                     # Évaluation finale sur le test set
```

Et dans `configs/` :

```
configs/
├── params.yaml          # déjà existant (Tâche 3)
└── model.yaml           # NOUVEAU — config modèle
```

**✅ Done when :** tous les fichiers `__init__.py` et les squelettes vides existent.

---

## Étape 2 — Dataset & DataLoader (Partie A)

**Fichier :** `src/data/dataset.py`

Ce qu'on doit implémenter :

| Élément | Description |
|---------|-------------|
| `MultimodalDataset` | Lit `data/processed/sens.npy`, `fut.npy`, `train_mask.npy`, `norm.json` |
| `__getitem__` | Retourne `{'inputs': {modal: tensor}, 'mask': {modal: bool}, 'y': tensor}` |
| `collate_fn` | Gère les tailles variables et les modalités absentes |
| Augmentations | Jitter de bruit sur les séries temporelles (train only) |
| Splits | Utilise `train_mask.npy` produit par la Tâche 3 (aucun nouveau split) |

**✅ Done when :** `DataLoader` itère sans erreur sur les données processed.

---

## Étape 3 — Baselines unimodales (Partie B)

Implémenter **2 baselines minimum** :

### Baseline 1 — Unimodal Capteurs (`src/models/encoders/sensor_encoder.py`)
- Entrée : `sens.npy` (série temporelle multi-capteurs)
- Architecture : CNN 1D (ou GRU) → représentation `d`-dimensionnelle
- Tête : régression → trajectoire future (`fut.npy`)

### Baseline 2 — Fusion simple (`src/models/fusion/concat.py`)
- Concaténation des représentations des deux modalités
- Même tête de régression

**Config (`configs/model.yaml`) :**
```yaml
modalities: [sensor, trajectory]
encoders:
  sensor: cnn1d
  trajectory: mlp
freeze_encoders: false
fusion:
  name: concat
  dim: 128
modality_dropout: 0.0
```

**✅ Done when :** un forward pass sur un batch factice renvoie la bonne shape.

---

## Étape 4 — Modèle de fusion cross-attention (Partie C)

**Fichier :** `src/models/fusion/cross_attention.py`

Points techniques :
1. **Architecture fidèle** à la description de la Tâche 3 (Q, K, V, multi-head)
2. **Encodeurs figés** au début → dégel progressif si temps disponible
3. **Modalité absente** → masque de présence, jeton appris ou mise à zéro
4. **Modality dropout** à l'entraînement (`modality_dropout: 0.2`)
5. **Pertes auxiliaires** unimodales pour équilibrer l'apprentissage

**Config (`configs/model.yaml`) :**
```yaml
fusion:
  name: cross_attention
  dim: 256
  heads: 4
  dropout: 0.1
```

**✅ Done when :** forward pass unimodal ET multimodal fonctionnent, shape correcte.

---

## Étape 5 — Boucle d'entraînement reproductible (Partie D.1 & D.2)

**Fichier :** `src/train.py`

Checklist :
- [ ] **Graines fixes** : `torch.manual_seed`, `numpy.random.seed`, `random.seed`
- [ ] **Early stopping** sur la loss de validation
- [ ] **Checkpoint** du meilleur modèle → `models/model.pt`
- [ ] **LR scheduler** (CosineAnnealingLR ou ReduceLROnPlateau)
- [ ] **Gradient clipping** (`torch.nn.utils.clip_grad_norm_`)
- [ ] **Logs structurés** : loss/métrique par époque, temps, mémoire
- [ ] **Test set évalué UNE seule fois** à la fin (jamais pendant le réglage)

**✅ Done when :** `python -m src.train` s'exécute jusqu'à la fin et sauvegarde `models/model.pt`.

---

## Étape 6 — Suivi MLflow (Partie D.3)

**Fichier :** `src/train.py` (intégration MLflow)

Ce qu'on enregistre dans chaque run :

| Élément | Contenu |
|---------|---------|
| Paramètres | Config modèle complète (encodeurs, fusion, lr, batch, epochs) |
| Traçabilité | Hash du commit Git + version DVC (`dvc.lock`) |
| Métriques | Loss train/val par époque, MAE/RMSE final sur test |
| Artefacts | `models/model.pt`, matrice de confusion, `configs/model.yaml` |
| Tags | `unimodal-sensor`, `fusion-simple`, `fusion-cross-attention` |

**Installation :**
```powershell
.venv\Scripts\pip.exe install mlflow
```

**✅ Done when :** `mlflow ui` affiche les 3 runs (2 baselines + fusion) avec toutes les métriques.

---

## Étape 7 — Tests unitaires du modèle (Partie C.3)

**Fichier :** `tests/test_model.py`

4 tests obligatoires :

```python
def test_output_shape()          # passe avant → shape (batch, horizon, 2)
def test_missing_modality()      # une modalité absente → pas d'erreur
def test_overfit_single_batch()  # loss → 0 en ~50 itérations sur 1 batch
def test_reproducibility()       # 2 runs même graine → résultats identiques
```

**✅ Done when :** `pytest -v tests/test_model.py` → 4 passed.

---

## Étape 8 — Pipeline DVC + CI (Partie D.1 & D.4)

### Mise à jour `dvc.yaml`

Ajouter les nouveaux stages :

```yaml
  features:
    cmd: python -m src.features
    deps: [data/processed, src/features.py]
    outs: [data/features]

  train:
    cmd: python -m src.train
    deps: [data/features, src/models, src/train.py, configs/model.yaml]
    params: [configs/params.yaml, configs/model.yaml]
    outs: [models/model.pt]

  evaluate:
    cmd: python -m src.evaluate
    deps: [models/model.pt, data/features]
    metrics:
      - reports/metrics.json:
          cache: false
    plots:
      - reports/plots
```

### Mise à jour CI (`.github/workflows/ci.yml`)

Ajouter un **smoke test** (1 époque, petit dataset, CPU) :
```yaml
- name: Smoke test training
  run: python -m src.train --smoke-test
```

**✅ Done when :** `dvc repro` complète tous les stages + CI passe au vert.

---

## Étape 9 — Résultats et analyse (Partie E)

Tableau de résultats à remplir :

| Modèle | Modalités | MAE (principal) | RMSE (secondaire) | Nb paramètres | Temps/époque |
|--------|-----------|-----------------|-------------------|---------------|--------------|
| Unimodal capteurs | sensor | ? | ? | ? | ? |
| Unimodal trajectoire | traj | ? | ? | ? | ? |
| Fusion simple | sensor+traj | ? | ? | ? | ? |
| Fusion cross-attention | sensor+traj | ? | ? | ? | ? |

Répondre aux **4 questions d'analyse** :
1. La fusion apporte-t-elle un gain (sur ≥ 3 graines) ?
2. Cross-attention > concaténation ? Surcoût justifié ?
3. Comportement quand une modalité est masquée au test ?
4. Courbes d'apprentissage : sur/sous-apprentissage ?

**✅ Done when :** `reports/metrics.json` contient les métriques de tous les modèles.

---

## Étape 10 — Rapport PDF + Git tag

### Rapport (`docs/rapport_tache4.md` → PDF)
Sections (8–12 pages) :
1. Introduction
2. Chargement des données (Partie A)
3. Baselines (Partie B)
4. Implémentation fusion (Partie C) + écarts vs Tâche 3
5. Protocole d'entraînement (Partie D)
6. Tableau de résultats + analyse critique (Partie E)
7. Pistes pour la Tâche 5

### Git
```powershell
git add .
git commit -m "Tâche 4 — implémentation et entraînement modèles multimodaux"
git tag task4
git push origin main --tags
```

**✅ Done when :** tag `task4` visible sur GitHub, PDF dans `docs/`.

---

## Récapitulatif des livrables

| Livrable | Fichier/Commande |
|----------|-----------------|
| Code modèles | `src/models/` |
| Dataset PyTorch | `src/data/dataset.py` |
| Entraînement | `src/train.py`, `src/evaluate.py` |
| Config modèle | `configs/model.yaml` |
| Tests modèle | `tests/test_model.py` |
| Pipeline DVC | `dvc.yaml` (mis à jour) |
| Métriques | `reports/metrics.json` |
| MLflow | `mlruns/` (local) |
| Rapport | `docs/rapport_tache4.pdf` |
| Tag Git | `task4` |

---

## Barème (20 pts)

| Partie | Points |
|--------|--------|
| A — Dataset, collate, augmentations | 2.5 |
| B — Baselines unimodales + fusion simple | 3 |
| C — Fusion cross-attention (fidélité, modularité, tests) | 4.5 |
| D — Reproductibilité, pipeline, MLflow, CI | 4 |
| E — Résultats + analyse critique | 4 |
| Rapport + démonstration | 2 |
| **Total** | **20** |
