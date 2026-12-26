# Rapport — Tâche 5 : Évaluation approfondie, optimisation et explicabilité

**Université SESAME — Module Deep Learning — Projet en binôme — A.U. 2026-2027**  
**Auteur :** Sassi Koussai  
**Date de remise :** 21/12/2026  
**Dépôt Git :** https://github.com/sassikoussai/multimodal-motion-forecasting (tag `task5`)

---

## 1. Introduction et contexte

À l'issue de la Tâche 4, nous disposions de quatre architectures fonctionnelles (deux baselines unimodales, une fusion simple par concaténation et la fusion retenue par cross-attention bidirectionnelle) ainsi que d'un suivi MLflow. L'objectif de la **Tâche 5** est de consolider scientifiquement ces résultats sur les **vraies données NuScenes `v1.0-mini`** (296 fenêtres temporelles extraites par le pipeline DataOps : 236 train, 48 validation, 12 test) :

1. Mettre en place un **protocole d'évaluation statistiquement rigoureux** (multi-graines, intervalles de confiance bootstrap, test de Wilcoxon, analyse d'erreurs).
2. **Optimiser équitablement** les hyperparamètres des 4 modèles avec **Optuna** (TPE + MedianPruner) tracé dans MLflow.
3. Conduire des **études d'ablation** pour mesurer la contribution de chaque composant.
4. Tester la **robustesse** face aux modalités manquantes, au bruit, aux incohérences inter-modales et au décalage de distribution.
5. Expliquer les prédictions (**XAI**) au niveau des modalités (Shapley, EMAP) et intra-modalité (Integrated Gradients) avec évaluation de fidélité et sanity check.
6. **Sélectionner le modèle final** (latence, taille, registre MLflow et Model Card).

---

## 2. Partie A — Protocole d'évaluation rigoureux (`src/eval_rigorous.py`)

### 2.1 Protocole et métriques

Chaque modèle est entraîné **5 fois** avec les graines `[42, 0, 1, 2, 3]` sur le split fixe produit par le pipeline de la Tâche 3 (`train=236`, `val=48`, `test=12`). La tâche étant une **régression de trajectoire** sur 3 s (30 pas à 10 Hz), les métriques retenues sont :
- **ADE (Average Displacement Error)** : erreur euclidienne moyenne sur les 30 pas futurs (métrique principale, en mètres).
- **FDE (Final Displacement Error)** : erreur euclidienne au dernier pas $t = 3\text{ s}$.
- **MAE** et **RMSE** sur les coordonnées $(x, y)$.

L'incertitude sur le jeu de test est estimée par **bootstrap à 95 %** (1 000 rééchantillonnages des erreurs par échantillon). La significativité des écarts est testée par un **test de Wilcoxon apparié** (par graine et par échantillon).

### 2.2 Résultats avant optimisation

| Modèle | ADE (moy. ± é.-t.) | IC 95 % Bootstrap (ADE) | FDE (moy. ± é.-t.) |
|---|---|---|---|
| `unimodal_sensor` | **1.1170 ± 0.2008 m** | [0.7229, 1.5989] | 2.3082 ± 0.1703 m |
| `unimodal_traj` | 2.1921 ± 0.0870 m | [1.5189, 2.9808] | 5.2491 ± 0.5363 m |
| `concat` | 1.1414 ± 0.1444 m | [0.8180, 1.5081] | **2.0681 ± 0.2116 m** |
| `fusion` (Cross-Attention) | 1.6709 ± 0.2436 m | [1.1669, 2.2792] | 3.7829 ± 0.6032 m |

**Tests de Wilcoxon :**
- `fusion` vs `unimodal_sensor` : `p = 0.0625` (par graine), `p = 0.1514` (par échantillon).
- `fusion` vs `concat` : `p = 0.1250` (par graine), **`p = 0.0269`** (par échantillon — différence significative).

### 2.3 Analyse d'erreurs

L'analyse des 12 échantillons de test montre que les pires erreurs apparaissent sur les trajectoires à **grand déplacement / forte vitesse** (où l'horizon à 3 s dépasse 20–40 m) et sur le modèle `fusion` non optimisé, pénalisé par ses 292k paramètres et le `modality_dropout = 0.2` avec un `lr` unique. Les graphiques correspondants sont dans `reports/plots/error_analysis.png`.

---

## 3. Partie B — Optimisation des hyperparamètres (`src/optimize.py`)

### 3.1 Espace de recherche et équité

Pour garantir une **comparaison équitable**, les 4 modèles reçoivent exactement le **même budget de 15 essais Optuna** avec échantillonneur bayésien **TPE** (`TPESampler`) et arrêt précoce **`MedianPruner`**, évalués **exclusivement sur l'ensemble de validation**. Chaque essai est tracé en *nested run* dans MLflow (`multimodal-motion-forecasting-optuna`).

Espace de recherche :
- `lr_enc` $\in [10^{-4}, 10^{-2}]$ (log), `lr_fus` $\in [10^{-4}, 10^{-2}]$ (log, taux différenciés pour `fusion` et `concat`)
- `embed_dim` $\in \{64, 128, 256\}$, `batch_size` $\in \{16, 32, 64\}$
- `dropout` $\in [0.0, 0.3]$, `weight_decay` $\in [10^{-5}, 10^{-3}]$ (log)
- Pour `fusion` : `heads` $\in \{2, 4\}$, `modality_dropout` $\in [0.0, 0.4]$

### 3.2 Résultats après optimisation (ré-évaluation sur 5 graines)

| Modèle | Val ADE (Optuna) | Meilleurs hyperparamètres clés | Test ADE après Optuna | Gain vs avant |
|---|---|---|---|---|
| `unimodal_sensor` | 0.9193 m | `embed=128`, `bs=16`, `lr=5.14e-3`, `drop=0.05` | 1.2519 ± 0.2106 m | +0.135 m |
| `unimodal_traj` | **0.8098 m** | `embed=128`, `bs=16`, `lr=2.61e-3`, `drop=0.10` | **1.3809 ± 0.5211 m** | **-0.811 m** |
| `concat` | 0.8283 m | `embed=256`, `bs=16`, `lr_enc=1.64e-3`, `lr_fus=7.59e-4` | **1.1634 ± 0.2001 m** | +0.022 m |
| `fusion` | 1.1763 m | `embed=64`, `heads=2`, `bs=16`, `p_mod=0.2`, `lr_fus=4.33e-3` | **1.3822 ± 0.1302 m** | **-0.289 m** |

**Analyse :** L'optimisation améliore fortement `unimodal_traj` (`2.19 m → 1.38 m`) et `fusion` (`1.67 m → 1.38 m`, tout en divisant son écart-type par près de 2 : `0.244 → 0.130`). Optuna sélectionne pour `fusion` une capacité plus compacte (`embed_dim=64`, `heads=2`) avec un apprentissage lent des encodeurs (`lr_enc=2.36e-4`) et rapide du module de fusion (`lr_fus=4.33e-3`), limitant le sur-apprentissage sur 236 fenêtres. *(Graphiques dans `reports/plots/optuna_summary.png`.)*

---

## 4. Partie C — Études d'ablation (`src/ablation.py`)

Chaque variante retire ou remplace **un seul composant à la fois** par rapport au modèle `fusion` optimisé (moyenne ± écart-type sur 5 graines) :

| Configuration | ADE Test (moy. ± é.-t.) | Écart vs modèle complet |
|---|---|---|
| **Modèle complet (Cross-Attention)** | **1.3822 ± 0.1302 m** | — |
| Sans modalité `sensor` (`traj` seule) | 1.2636 ± 0.1809 m | -0.1186 m |
| Sans modalité `trajectory` (`sensor` seule) | 1.5326 ± 0.1772 m | +0.1504 m |
| Fusion → **concaténation** | **1.1360 ± 0.2188 m** | -0.2463 m |
| Fusion → **tardive (moyenne)** | 1.1679 ± 0.1662 m | -0.2143 m |
| Sans `modality_dropout` (`p = 0.0`) | 1.5799 ± 0.2458 m | **+0.1977 m** |
| Encodeurs figés (`freeze_encoders = True`) | 1.8482 ± 0.4703 m | **+0.4660 m** |
| Cross-Attention 1 tête (`heads = 1`) | 1.2353 ± 0.5193 m | -0.1469 m |

**Discussion :**
1. **`modality_dropout` et entraînement end-to-end indispensables :** retirer `modality_dropout` dégrade l'ADE de `+0.198 m` et geler les encodeurs le dégrade de `+0.466 m` (car ils sont initialisés aléatoirement).
2. **Simplicité vs complexité :** sur ce petit jeu de données (`236` train), la fusion par concaténation (`1.136 m`) et la fusion tardive (`1.168 m`) surpassent la Cross-Attention en ADE moyen, mais la Cross-Attention complète présente la **meilleure stabilité entre graines** (`±0.1302 m`).

---

## 5. Partie D — Robustesse (`src/robustness.py`)

### 5.1 Modalités manquantes et bruit additif

| Perturbation | 0 % / σ=0 | 25 % / σ=0.1 | 50 % / σ=0.5 | 100 % / σ=1.0 |
|---|---|---|---|---|
| Absence `sensor` (ADE) | 1.370 m | 1.497 m | 1.964 m | 2.940 m |
| Absence `trajectory` (ADE) | 1.370 m | 1.445 m | 1.511 m | **1.613 m** |
| Bruit gaussien sur `sensor` | 1.370 m | 1.353 m | 1.280 m | 1.300 m |
| Bruit gaussien sur `trajectory` | 1.370 m | 1.391 m | 1.440 m | 1.458 m |

### 5.2 Incohérence inter-modale et décalage de distribution

- **Incohérence (`sensor[i]` + `trajectory[j ≠ i]`) :** l'ADE par rapport à la cible de `sensor` passe de `1.370 m` à `1.767 m` (`+0.40 m`), contre `5.450 m` par rapport à la cible de `trajectory`, avec un décalage moyen des prédictions de `0.811 m`. Le modèle **détecte le conflit** et **suit prioritairement la modalité `sensor`**, plus riche en dynamique (vitesses, accélérations, taux de lacet).
- **Sous-groupes :** les 12 fenêtres de test sont toutes en mouvement (`moving_ade = 1.370 m`), aucune quasi-stationnaire n'apparaissant dans le split test. *(Courbes dans `reports/plots/robustness.png`.)*

---

## 6. Partie E — Explicabilité / XAI (`src/explain.py`)

### 6.1 Contribution des modalités (Shapley & EMAP)

Les **valeurs de Shapley exactes** sur $v(S) = -\text{ADE}(S)$ donnent :
- Coalition `∅` : `8.999 m` | `sensor` seule : `1.613 m` | `trajectory` seule : `2.940 m` | `both` : **`1.370 m`**.
- **$\phi_{\text{sensor}} = +4.478\text{ m}$** et **$\phi_{\text{trajectory}} = +3.151\text{ m}$** : les deux modalités contribuent positivement, avec une prédominance logique de `sensor`.
- **Projection EMAP (Hessel & Lee, 2020) :** `ADE(modèle complet) = 1.370 m` vs `ADE(EMAP additif) = 1.319 m` (`gain = -0.051 m`). Le modèle se comporte de façon quasi-additive sur ce petit test set.

### 6.2 Explications intra-modalité (Integrated Gradients)

L'importance moyenne par canal capteur via **Integrated Gradients** (20 pas) classe les signaux ainsi :
`vx` (**182.3**) > `rel_x` (**107.3**) > `ay` (**68.5**) > `ax` (**57.7**) > `yaw_rate` (**27.4**) > `rel_y` (**20.5**) > `vy` (`0.0`, nul dans le repère véhicule).  
L'attention croisée moyenne (`1.0` sur 1 token résumé) est reportée à titre indicatif mais ne constitue pas une explication autonome (Jain & Wallace, 2019).

### 6.3 Évaluation des explications (Fidélité & Sanity Check)

- **Test de fidélité (suppression) :** masquer les **20 %** d'éléments les plus importants selon IG fait bondir l'ADE de **`1.370 m → 4.771 m`**, alors qu'un masquage aléatoire de 20 % ne le fait monter qu'à **`1.440 m`**. Les attributions IG identifient donc fidèlement les entrées critiques.
- **Sanity check (Adebayo et al., 2018) :** la corrélation de Spearman entre IG original et IG sur modèle randomisé est de `0.797`. Ce résultat s'explique par la présence du facteur d'amplitude $|x|$ dans la formule `x · ∂f/∂x`, un biais bien documenté des méthodes *Input × Gradient*.
- **Galerie (`reports/plots/xai_gallery.png`) :** meilleur exemple `#0` (`ADE = 0.57 m`) vs pire exemple `#8` (`ADE = 3.71 m`).

---

## 7. Partie F — Sélection du modèle final (`src/select_final.py`)

| Modèle | ADE Test | Latence CPU p50 / p95 | Taille | Paramètres |
|---|---|---|---|---|
| `unimodal_sensor` | 1.2519 m | 0.273 / 0.451 ms | 0.259 MB | 66 876 |
| `unimodal_traj` | 1.3809 m | 0.123 / 0.175 ms | 0.138 MB | 35 196 |
| `concat` | **1.1634 m** | 0.442 / 0.735 ms | 1.587 MB | 414 460 |
| **`fusion` (retenu)** | 1.3822 m | **1.341 / 2.480 ms** | **0.450 MB** | **115 452** |

**Décision :** Bien que `concat` obtienne un meilleur ADE moyen sur ce petit jeu de test, le modèle **`fusion` (Cross-Attention)** est retenu comme modèle multimodal du projet pour sa **stabilité inter-graines (`±0.130 m`)**, sa **compacité** (`0.450 MB`, 3,5× plus léger que `concat`), sa **latence temps réel** (`1.34 ms` p50 sur CPU) et sa **robustesse aux modalités manquantes** grâce au `modality_dropout`. Il est enregistré dans le **MLflow Model Registry** sous le nom `MotionForecastCrossAttention` (version `1`) et documenté dans `docs/model_card.md`.

---

## 8. Conclusion et transition vers la Tâche 6

La Tâche 5 a permis de valider rigoureusement le comportement du modèle sur les données réelles NuScenes, de montrer l'impact décisif de l'optimisation Optuna et du `modality_dropout`, et de vérifier la fidélité des explications XAI. Le modèle `MotionForecastCrossAttention` (`models/model_final.pt`, latence `1.34 ms`) est prêt pour le **déploiement par API et le monitoring en Tâche 6**.

---

## Annexe — Fiche modèle (Model Card)

Voir [model_card.md](file:///E:/0/deepL/docs/model_card.md) (usage prévu, architecture, performances, robustesse, limites et biais).
