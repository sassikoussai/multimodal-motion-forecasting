# Partie B — Fusion de données multimodales

## 1. État de l'art

La fusion multimodale consiste à combiner plusieurs sources d'information pour améliorer les prédictions d'un modèle. Dans la littérature, trois grandes familles d'approches existent.

### 1.1 Tableau comparatif des approches

| Approche | Principe | Avantages | Inconvénients | Exemples |
|---|---|---|---|---|
| **Fusion précoce (Early)** | Concaténation des données brutes avant tout encodeur | Simple à implémenter | Modalités hétérogènes difficiles à combiner ; sensible aux modalités manquantes | Concaténation image + vecteur |
| **Fusion tardive (Late)** | Un modèle par modalité, combinaison des prédictions finales | Robuste aux modalités manquantes ; facile à entraîner séparément | Perd les interactions entre modalités | Moyenne pondérée de scores |
| **Fusion intermédiaire (Intermediate)** | Encodeurs séparés, fusion des représentations latentes | Capture les interactions entre modalités ; meilleure performance | Plus complexe à entraîner | Attention croisée, FiLM, Tensor Fusion |
| **Fusion par attention croisée** | Chaque modalité interroge l'autre via un mécanisme d'attention | Très expressif ; pondération dynamique selon le contexte | Coût computationnel élevé | Multimodal Transformer (Tsai et al., 2019) |
| **FiLM (Feature-wise Linear Modulation)** | Une modalité conditionne l'autre via γ et β appris | Efficace avec peu de données ; asymétrique | Relation unilatérale entre modalités | Perez et al., AAAI 2018 |
| **Tensor Fusion Network** | Produit tensoriel des représentations de chaque modalité | Capture les interactions d'ordre supérieur | Explosion de la dimensionnalité | Zadeh et al., EMNLP 2017 |
| **Attention Bottleneck** | Tokens partagés entre modalités pour réduire le coût | Équilibre performance / efficacité | Moins expressif que l'attention complète | Nagrani et al., NeurIPS 2021 |

---

## 2. Choix et justification

### Approche retenue : Fusion intermédiaire avec attention croisée (Cross-Attention)

#### Pourquoi ce choix pour notre projet ?

Notre projet combine deux modalités très complémentaires mais structurellement différentes :

- **La caméra (CAM_FRONT)** fournit un contexte spatial riche : état de la route, présence d'obstacles, signalisation. C'est une information de haute dimension (image 2D).
- **Le CAN-bus** fournit des signaux dynamiques précis et ordonnés dans le temps : position XY, vitesse, accélération, taux de rotation. C'est une série temporelle de faible dimension mais très fiable.

La **fusion intermédiaire par attention croisée** est la plus adaptée pour trois raisons :

1. **Hétérogénéité des modalités** : les données brutes sont incomparables (pixels vs valeurs numériques). Il faut d'abord encoder chaque modalité séparément avant de les combiner.
2. **Complémentarité dynamique** : certaines frames caméra sont plus informatives que d'autres (virage, intersection). L'attention croisée permet au modèle d'apprendre *quand* regarder la caméra et *quand* faire confiance au CAN-bus.
3. **État de l'art en conduite autonome** : les architectures de type Transformer avec attention croisée dominent les benchmarks de prédiction de trajectoire (NuScenes, Argoverse).

#### Comparaison avec les alternatives écartées

- **Early fusion** : rejetée car combiner des pixels et des flottants bruts donne de mauvais résultats sans prétraitement lourd.
- **Late fusion** : rejetée car elle ne permet pas au modèle d'apprendre comment la caméra et le CAN-bus s'influencent mutuellement.
- **Tensor Fusion** : rejetée car le volume de données (mini-dataset) est insuffisant pour entraîner les interactions d'ordre supérieur.

---

## 3. Architecture proposée

### 3.1 Schéma général

```
┌─────────────────┐        ┌──────────────────┐
│  Image caméra   │        │  Fenêtre CAN-bus │
│  (H × W × 3)   │        │  (20 × 7)        │
└────────┬────────┘        └────────┬─────────┘
         │                          │
         ▼                          ▼
┌─────────────────┐        ┌──────────────────┐
│  Encodeur CNN   │        │  Encodeur MLP /  │
│  (ResNet-18     │        │  Transformer 1D  │
│   pré-entraîné) │        │                  │
│  → h_cam ∈ R^d  │        │  → h_can ∈ R^d   │
└────────┬────────┘        └────────┬─────────┘
         │                          │
         └──────────┬───────────────┘
                    ▼
         ┌─────────────────────┐
         │  Module de fusion   │
         │  Cross-Attention    │
         │  (CAN interroge CAM │
         │   et CAM interroge  │
         │   CAN)              │
         │  → z ∈ R^d          │
         └──────────┬──────────┘
                    ▼
         ┌─────────────────────┐
         │  Tête de prédiction │
         │  MLP → (30 × 2)     │
         │  positions futures  │
         └─────────────────────┘
```

### 3.2 Détail des composants

| Composant | Choix | Dimensions |
|---|---|---|
| Encodeur caméra | ResNet-18 pré-entraîné (ImageNet), couche FC retirée | h_cam ∈ ℝ^(n×d), d = 256 |
| Projection caméra | Linear(512 → 256) + LayerNorm | ℝ^(n×256) |
| Encodeur CAN-bus | Transformer 1D (2 couches, 4 têtes) | h_can ∈ ℝ^(20×256) |
| Module de fusion | Cross-Attention bidirectionnelle | z ∈ ℝ^256 |
| Tête de prédiction | MLP(256 → 512 → 60) reshape → (30, 2) | ŷ ∈ ℝ^(30×2) |

### 3.3 Description formelle du module de fusion

Soit **h_cam** ∈ ℝ^(n×d) la représentation de la caméra et **h_can** ∈ ℝ^(T×d) la représentation du CAN-bus.

**Attention croisée CAN → CAM** (le CAN-bus interroge la caméra) :

```
Q_1 = h_can · W_Q1
K_1 = h_cam · W_K1
V_1 = h_cam · W_V1
z_1 = softmax(Q_1 · K_1^T / √d) · V_1
```

**Attention croisée CAM → CAN** (la caméra interroge le CAN-bus) :

```
Q_2 = h_cam · W_Q2
K_2 = h_can · W_K2
V_2 = h_can · W_V2
z_2 = softmax(Q_2 · K_2^T / √d) · V_2
```

**Fusion finale :**

```
z = Pooling(z_1) + Pooling(z_2)   # z ∈ ℝ^d
```

---

## 4. Pseudo-algorithme de la passe avant

```
Entrées : image x_cam, fenêtre CAN-bus x_can, masque optionnel mask_cam
Encodeurs : E_cam (ResNet-18), E_can (Transformer), module F (Cross-Attention), tête H (MLP)

1.  h_cam  ← Proj_cam(E_cam(x_cam))          # h_cam ∈ ℝ^(n×256)
2.  h_can  ← E_can(x_can)                    # h_can ∈ ℝ^(20×256)
3.  si mask_cam = 0 :
        h_cam ← token_absent_appris           # modalité caméra manquante
4.  z_1   ← CrossAttn(Q=h_can, K=h_cam, V=h_cam)   # CAN interroge CAM
5.  z_2   ← CrossAttn(Q=h_cam, K=h_can, V=h_can)   # CAM interroge CAN
6.  z     ← MeanPool(z_1) + MeanPool(z_2)    # z ∈ ℝ^256
7.  ŷ     ← H(z)                              # ŷ ∈ ℝ^(30×2)  positions futures
8.  L     ← L_ADE(ŷ, y) + λ · L_FDE(ŷ, y)   # fonction de perte
9.  rétropropagation et mise à jour des paramètres
```

---

## 5. Fonction de perte

**Perte principale — ADE (Average Displacement Error) :**

```
L_ADE = (1/T) · Σ_t || ŷ_t - y_t ||_2
```

**Perte secondaire — FDE (Final Displacement Error) :**

```
L_FDE = || ŷ_T - y_T ||_2
```

**Perte totale :**

```
L = L_ADE + λ · L_FDE      (λ = 0.5 recommandé)
```

---

## 6. Traitement des modalités manquantes

Si la caméra est absente (image corrompue ou manquante en production) :
- Un **token appris** `token_absent` ∈ ℝ^d remplace h_cam
- Le modèle apprend ainsi à fonctionner avec le CAN-bus seul
- Pendant l'entraînement : **modality dropout** à 20% (supprimer aléatoirement la caméra)

---

## 7. Baselines de comparaison

| Modèle | Description |
|---|---|
| **Baseline CAN seul** | Transformer 1D sur la fenêtre CAN-bus uniquement → (30×2) |
| **Baseline CAM seul** | ResNet-18 → MLP → (30×2) |
| **Baseline concaténation** | h_cam et h_can concaténés → MLP (fusion early latente) |
| **Notre modèle** | Cross-Attention bidirectionnelle |

---

## 8. Protocole d'évaluation

**Métriques :**
- **ADE** (Average Displacement Error) : erreur moyenne sur les 30 pas futurs
- **FDE** (Final Displacement Error) : erreur au dernier pas de temps (t=3s)

**Études d'ablation :**
1. Retrait de la caméra → mesure de la contribution visuelle
2. Retrait du CAN-bus → mesure de la contribution dynamique
3. Remplacement du Cross-Attention par une concaténation simple
4. Attention unidirectionnelle vs bidirectionnelle

**Split train/val :**
- Entraînement : toutes les scènes sauf `scene-1077` et `scene-1094`
- Validation : `scene-1077` et `scene-1094`

---

## 9. Intégration au pipeline (Partie A)

| Nouvelle étape DVC | Description |
|---|---|
| `extract_features` | Passe les images dans ResNet-18 et sauvegarde les features (`.npy`) |
| `align_features` | Aligne les features caméra avec les fenêtres CAN-bus par timestamp |
| `cache_representations` | Sauvegarde les paires (h_cam, h_can) pour accélérer l'entraînement |
| `train` | Entraîne le modèle de fusion sur les données préparées |
| `evaluate` | Calcule ADE et FDE sur le split de validation |

---

## Références

- [1] Tsai et al., *Multimodal Transformer for Unaligned Multimodal Language Sequences*, ACL 2019
- [2] Nagrani et al., *Attention Bottlenecks for Multimodal Fusion*, NeurIPS 2021
- [3] Perez et al., *FiLM: Visual Reasoning with a General Conditioning Layer*, AAAI 2018
- [4] Zadeh et al., *Tensor Fusion Network for Multimodal Sentiment Analysis*, EMNLP 2017
- [5] Baltrušaitis et al., *Multimodal Machine Learning: A Survey and Taxonomy*, IEEE TPAMI 2019
- [6] Caesar et al., *nuScenes: A multimodal dataset for autonomous driving*, CVPR 2020
