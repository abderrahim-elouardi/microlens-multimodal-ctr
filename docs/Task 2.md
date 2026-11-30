# Architecture DIN (*Deep Interest Network*) — Task 2 : Prédiction CTR

## 1. Principe fondamental : l'Attention Ciblée

Introduit par Alibaba pour la prédiction de taux de clic (CTR), le **DIN (*Deep Interest Network*)** repose sur un principe clé : **les centres d'intérêt d'un utilisateur sont multiples et doivent être activés dynamiquement en fonction de la vidéo candidate recommandée.**

Contrairement aux architectures séquentielles classiques (comme le *Two-Tower* de la Task 1) qui compressent tout l'historique en **un seul vecteur fixe** via une moyenne simple, le DIN utilise une **unité d'activation locale (*Local Activation Unit*)** :

* **Exemple concret :** Un utilisateur regarde habituellement des vidéos de *football*, de *cuisine* et de *programmation*. Si la vidéo candidate est un résumé de match de football, le réseau d'attention attribue un poids élevé ($\alpha_j \approx 0.85$) aux vidéos de football de son historique et un poids quasi nul ($\alpha_j \approx 0.01$) aux vidéos de cuisine et de code.
* **Impact :** Le vecteur d'intérêt de l'utilisateur n'est plus statique — il s'adapte dynamiquement à chaque vidéo candidate.

---

## 2. Pourquoi utiliser DIN dans la Task 2 ?

* **Éviter la dilution des intérêts sur 50 vidéos :** Dans *MicroLens_1M_x2*, la séquence `hist_seq` regroupe jusqu'à 50 vidéos courtes aux thématiques variées. Une moyenne simple mélange tous ces sujets en un vecteur flou, alors que le DIN isole uniquement les signaux historiques pertinents pour la vidéo cible.
* **Exploiter l'espace multimodal 128-d de la Task 1 :** L'encodeur multimodal a projeté dans $\mathbb{R}^{128}$ des vidéos proches visuellement (CLIP) et sémantiquement (BERT). L'attention du DIN compare directement la vidéo candidate aux 50 vidéos passées dans cet espace latent pour détecter des affinités de style ou de sujet.
* **Généralisation aux nouveaux contenus (*Cold-Start*) :** Les vecteurs 128-d issus de `item_info_custom.parquet` reposant sur le contenu multimédia et étant figés, le DIN calcule des scores d'attention fiables même sur des vidéos récentes ayant peu d'interactions dans `train.parquet`.

---

## 3. Implémentation dans `DINCTRPredictor` (`din_model.py`)

Le traitement d'un batch suit **4 étapes successives** :

### Étape 1 : Représentation riche de chaque vidéo ($160\text{-d}$)
Pour la vidéo candidate (`item_id`) et pour chacune des 50 vidéos de l'historique (`hist_seq`), le modèle combine :
1. Le vecteur multimodal **figé** ($128\text{-d}$) lu depuis `item_info_custom.parquet`.
2. La moyenne des embeddings **entraînables** de ses 5 `item_tags` ($32\text{-d}$).
3. Une normalisation `LayerNorm(160)` stabilisant les échelles entre modalités, produisant $\mathbf{v}_{\text{target}} \in \mathbb{R}^{160}$ et $\mathbf{V}_{\text{hist}} \in \mathbb{R}^{50 \times 160}$.

### Étape 2 : Calcul des poids d'attention (`LocalActivationUnit`)
Pour chaque vidéo passée $\mathbf{v}_j$ ($j \in \{1, \dots, 50\}$), le réseau construit un vecteur d'interaction explicite de $640$ dimensions :
$$\mathbf{a}_j = \big[\mathbf{v}_j, \; \mathbf{v}_{\text{target}}, \; \mathbf{v}_j - \mathbf{v}_{\text{target}}, \; \mathbf{v}_j \odot \mathbf{v}_{\text{target}}\big] \in \mathbb{R}^{640}$$

Ce vecteur traverse un petit MLP (`Linear(640, 128) -> PReLU -> Linear(128, 64) -> PReLU -> Linear(64, 1)`) générant un score brut $s_j$. Les positions de *padding* (`hist_seq == 0`) sont masquées à `-1e4`, puis un `Softmax` calcule les poids d'attention $\alpha_j$ permettant d'extraire le vecteur d'intérêt ciblé :
$$\mathbf{u}_{\text{interest}} = \sum_{j=1}^{50} \alpha_j \mathbf{v}_j \in \mathbb{R}^{160}$$

### Étape 3 : Intégration du profil collaboratif (`user_id`)
En parallèle, l'identifiant `user_id` passe dans une table `nn.Embedding` entraînable de $32\text{-d}$ ($\mathbf{u}_{\text{id}}$) pour capturer l'activité globale et les préférences intrinsèques de l'utilisateur (avec repli automatique sur l'indice `0` pour les utilisateurs inconnus en validation).

### Étape 4 : Croisement final et prédiction CTR (MLP)
Le modèle concatène l'ensemble des signaux comportementaux et multimodaux en un vecteur de **$672$ dimensions** :
$$\mathbf{z} = \big[\mathbf{u}_{\text{id}} \; (32), \;\; \mathbf{v}_{\text{target}} \; (160), \;\; \mathbf{u}_{\text{interest}} \; (160), \;\; \mathbf{v}_{\text{target}} \odot \mathbf{u}_{\text{interest}} \; (160), \;\; \mathbf{v}_{\text{target}} - \mathbf{u}_{\text{interest}} \; (160)\big]$$

Ce vecteur traverse enfin le classifieur dense (`256 -> 128 -> 1` avec `BatchNorm1d`, `SiLU` et `Dropout(0.25)`) qui prédit le logit de clic optimisé par `BCEWithLogitsLoss`.

---

## 4. Synthèse : Task 1 vs Task 2

| Critère | Task 1 (`TwoTowerProxy`) | Task 2 (`DINCTRPredictor`) |
| :--- | :--- | :--- |
| **Objectif** | Apprendre la géométrie multimodale des vidéos | Prédire avec précision la probabilité de clic (CTR) |
| **Profil utilisateur** | Moyenne simple de l'historique (statique) | **Attention ciblée DIN** (dynamique selon la cible) |
| **Interactions** | Produit scalaire unique entre deux tours | Croisements explicites ($\odot$, $-$) + MLP profond |
| **Poids des vidéos** | Entraînés de bout en bout (CLIP + BERT + GMU) | **Figés (`item_info_custom.parquet`)** pour éviter le surapprentissage |