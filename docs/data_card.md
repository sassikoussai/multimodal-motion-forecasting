# Data Card — NuScenes v1.0-mini Multimodal Motion Dataset

**Projet :** Prédiction de trajectoire multimodale (Université SESAME, A.U. 2026-2027)  
**Version :** 1.0 (mise à jour Tâche 6 — déploiement & surveillance)

---

## 1. Origine et composition

- **Source :** NuScenes `v1.0-mini` (données publiques de conduite urbaine — Boston & Singapour, Motional).
- **Modalités retenues :**
  1. **Capteurs CAN-bus (`sensor`)** : tenseur `(N, 20, 7)` à 10 Hz (`rel_x, rel_y, vx, vy, ax, ay, yaw_rate`) sur 2 s d'historique.
  2. **Trajectoire passée (`trajectory`)** : tenseur `(N, 20, 2)` (`rel_x, rel_y`) dans le repère du véhicule à $t_0$.
- **Cible (`fut.npy`) :** `(N, 30, 2)` positions futures sur 3 s à 10 Hz.
- **Volume :** 296 fenêtres extraites (`train=236`, `val=48`, `test=12`) sans fuite entre scènes (`VAL_SCENES = [scene-1077, scene-1094]`).

---

## 2. Prétraitement et conditions de production

- **Nettoyage :** exclusion des fenêtres hors plage CAN (`98`), coupures CAN > `0.2 s`, vitesses > `40 m/s`, accélérations > `15 m/s²`.
- **Normalisation :** Z-score (`norm.json`) calculée **uniquement sur l'ensemble d'entraînement** et réutilisée à l'identique en production (`src/serving/preprocess.py`).
- **Surveillance en production :**
  - Les données brutes de production ne sont **jamais conservées** dans les journaux (`reports/inference_log.jsonl` ne stocke que des moyennes agrégées anonymisées).
  - La dérive est mesurée par test de Kolmogorov-Smirnov (`p < 0.05`) et distance de Wasserstein par rapport à `train`.

---

## 3. Données personnelles, cadre légal et biais

- **Données personnelles :** Le sous-ensemble utilisé ne contient **ni images caméra brutes, ni visages, ni plaques d'immatriculation, ni identifiants conducteurs** — uniquement des mesures cinématiques relatives (vitesse, accélération, déplacement local).
- **Cadre juridique :**
  - **Loi organique tunisienne n° 2004-63 du 27 juillet 2004** (protection des données à caractère personnel) : principe de minimisation, finalité explicite, non-conservation des données brutes identifiantes et sécurisation des accès.
  - **RGPD (UE 2016/679)** : même approche *privacy by design* (pseudonymisation/agrégation des logs d'inférence, durée de rétention limitée des métriques).
- **Biais identifiés :** Sur-représentation de trajets urbains de jour et faible taille de `v1.0-mini` (10 scènes), entraînant un décalage naturel de distribution entre scènes d'entraînement et scènes de validation/test.
