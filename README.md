# deepL — Pipeline multimodal NuScenes

Projet Deep Learning — Tâche 3 — Automatisation DataOps du pipeline multimodal.

## Présentation

Ce dépôt implémente un pipeline de données automatisé, testé, versionné et reproductible pour le dataset **NuScenes mini**. Il produit des tenseurs de fenêtrage passé/futur à partir des caméras et des données CAN-bus, prêts pour l'entraînement d'un modèle de prédiction de trajectoire.

## Structure du dépôt

```
deepL/
├── configs/           # params.yaml : tous les paramètres du pipeline
├── data/
│   ├── raw/           # données brutes (suivies par DVC, ignorées par Git)
│   ├── interim/       # données extraites
│   └── processed/     # tenseurs finaux (.npy, .json)
├── src/
│   ├── common/        # config et logging
│   ├── ingestion/     # chargement NuScenes + CAN-bus
│   ├── preprocessing/ # utilitaires (interpolation, nettoyage)
│   ├── alignment/     # fenêtrage passé/futur
│   └── fusion/        # (réservé — Partie B)
├── tests/             # tests de régression
├── dvc.yaml           # définition des étapes du pipeline
├── .github/workflows/ # intégration continue (GitHub Actions)
└── README.md
```

## Installation

```bash
git clone <url-du-depot>
cd deepL
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -e ".[dev]"
```

## Récupération des données (DVC)

Les données sont versionnées avec DVC et stockées sur Google Drive.

```bash
dvc pull
```

Si c'est la première fois, DVC vous demandera de vous authentifier avec Google.

> **Note :** Le fichier `data/raw/v1.0-mini.tgz` doit être présent pour lancer le pipeline complet.

## Lancer le pipeline complet

```bash
dvc repro
```

Cette commande unique reconstruit toutes les données préparées à partir des sources brutes.

## Lancer les tests

```bash
pytest -v
```

Le test de régression (`test_nuscenes_regression`) nécessite le fichier `data/raw/v1.0-mini.tgz`. Sans lui, il est automatiquement ignoré.

## Paramètres

Tous les paramètres sont externalisés dans [`configs/params.yaml`](configs/params.yaml) :

| Paramètre | Valeur | Description |
|---|---|---|
| `HZ` | 10 | Fréquence d'échantillonnage (Hz) |
| `HIST_S` | 2.0 | Durée de la fenêtre passée (secondes) |
| `FUT_S` | 3.0 | Durée de la fenêtre future (secondes) |
| `FRAME_STRIDE` | 6 | Pas entre les frames caméra |
| `MAX_GAP_S` | 0.2 | Gap CAN-bus maximum toléré (secondes) |
| `MAX_SPEED` | 40.0 | Vitesse maximale plausible (m/s) |
| `MAX_ACC` | 15.0 | Accélération maximale plausible (m/s²) |
| `CAMERA` | CAM_FRONT | Caméra utilisée |

## Intégration continue

À chaque push, GitHub Actions exécute automatiquement le lint et les tests unitaires. Voir [`.github/workflows/ci.yml`](.github/workflows/ci.yml).
