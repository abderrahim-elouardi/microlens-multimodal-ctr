# Entraînement de `MultimodalItemEncoder` (Task 1)

## Objectif
Transformer les attributs bruts de chaque vidéo (Image CLIP, Texte BERT, Tags, Popularité) en un **vecteur dense de 128 dimensions** aligné sur les préférences réelles des utilisateurs, avant l'entraînement du modèle CTR final (Task 2).

---

## Architecture d'entraînement : `TwoTowerProxy`

Pour apprendre une représentation géométrique pertinente sans supervision directe sur les vecteurs, l'encodeur est encapsulé dans une architecture **Two-Tower** à poids partagés, entraînée sur les **5,85 millions d'interactions** de `train.parquet`.

### Données d'entrée (1 ligne de `train.parquet`)
* **`hist_seq`** : `[12, 85, 304, 0, ..., 0]` — les 50 dernières vidéos regardées (complétées par des `0`).
* **`item_id`** : `910` — la vidéo cible recommandée.
* **`label`** : `1` (clic) ou `0` (ignoré).

---

## Pipeline en 4 étapes

### 1. Encodage de la vidéo cible (`Tour Item`)
Les modalités brutes de la vidéo `910` traversent `MultimodalItemEncoder`. La *Gated Multimodal Unit* (GMU) pondère dynamiquement chaque modalité et normalise le vecteur de sortie sur l'hypersphère unité :
$$\mathbf{v}_{\text{cible}} \in \mathbb{R}^{128}, \quad \|\mathbf{v}_{\text{cible}}\|_2 = 1$$

### 2. Construction du profil utilisateur (`Tour Utilisateur`)
Le **même** encodeur (poids partagés) projette chaque vidéo valide de `hist_seq` (`12`, `85`, `304`). Un masque binaire (`hist_ids != 0`) élimine le padding, puis les vecteurs sont moyennés et normalisés :
$$\mathbf{u} = \text{Normalize}\left(\frac{1}{|H|} \sum_{i \in H} \mathbf{v}_i\right) \in \mathbb{R}^{128}$$

> **Optimisation GPU (`torch.unique`) :** Les vidéos apparaissant plusieurs fois dans un batch de `4096` lignes ne sont encodées qu'une seule fois, accélérant le calcul d'environ 5×.

### 3. Score d'affinité (Similarité Cosinus)
Les deux vecteurs étant normalisés ($L_2$), leur produit scalaire mesure directement leur similarité cosinus, modulée par une température $\tau = 0.1$ :
$$\text{logit} = \frac{\mathbf{u} \cdot \mathbf{v}_{\text{cible}}}{\tau}$$

### 4. Rétropropagation (`BCEWithLogitsLoss`)
* **Si `label = 1` (clic) :** Rapproche $\mathbf{v}_{\text{cible}}$ des vidéos de l'historique $\mathbf{u}$ et ajuste les portes GMU pour privilégier les modalités explicatives (ex. : style visuel CLIP vs texte BERT).
* **Si `label = 0` (ignoré) :** Éloigne $\mathbf{v}_{\text{cible}}$ de $\mathbf{u}$ dans l'espace latent 128-d.

---

## Résultat & Transition vers la Task 2

| Composant | Rôle pendant la Task 1 | Statut après entraînement |
| :--- | :--- | :--- |
| **`TwoTowerProxy`** | Tuteur comportemental (calcul d'affinité utilisateur–vidéo) | **Écarté** |
| **`MultimodalItemEncoder`** | Projection multimodale vers $\mathbb{R}^{128}$ | **Conservé & figé** |
| **`item_info_custom.parquet`** | Matrice pré-calculée des `91 718` vidéos `(91718, 128)` | **Injecté dans le modèle CTR (Task 2)** |