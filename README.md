# MicroLens-1M — Prédiction de CTR Multimodale avec DIN (`microlens-multimodal-ctr`)

> 🎥 **Vidéo de présentation :** [Voir la présentation du projet (Architecture, Méthodologie & Résultats)](https://VOTRE_LIEN_VIDEO_ICI)

Pipeline complet de recommandation vidéo personnalisée à grande échelle sur le benchmark **MicroLens-1M** (`MicroLens_1M_x2`, **6,15 millions** d'interactions et **91 717** vidéos), conçu pour s'entraîner efficacement sur un seul GPU **Tesla T4** grâce à une architecture découplée et à la précision mixte (**AMP FP16**).

---

## 1. Architecture Découplée (Task 1 & Task 2)

Afin de réduire l'empreinte mémoire et d'accélérer la convergence du modèle de prédiction de clic (CTR), le pipeline sépare l'extraction des représentations multimodales de la modélisation comportementale :

### Task 1 — Encodage Multimodal par Fusion Gated (`src/task1_multimodal/`)
* **Descripteurs bruts (`591 Mo`) :** Embeddings visuels **CLIP-RN50** (`1024-d`), embeddings textuels **BERT** (`768-d`), tags thématiques (`5` tags par vidéo) et signaux d'engagement (`likes`, `views`) issus de `item_raw_feature.parquet` et `item_info.parquet`.
* **Compression (`51 Mo`) :** Une unité de fusion multimodale (**GMU — *Gated Multimodal Unit***) projette et aligne ces modalités dans un espace latent compact de **128 dimensions** (`data/embeddings/item_multimodal_128d.npy`, matrice `(91 718, 128)` où l'indice `0` est réservé au *padding*).

### Task 2 — Deep Interest Network Multimodal (`src/task2_ctr/`)
* **Réutilisation figée :** La table d'embeddings multimodaux de **51 Mo** issue de la Task 1 est chargée sans mise à jour des poids (`freeze=True`) afin de concentrer la capacité d'apprentissage sur les interactions utilisateur-vidéo.
* **Attention locale DIN (`din_model.py`) :** Pour chaque exposition `(user_id, item_id)`, une *Activation Unit* calcule des poids d'attention adaptatifs $\alpha_i$ entre la vidéo candidate et chacune des **50 dernières vidéos** de l'historique `hist_seq` (ordonnées chronologiquement avec *left-padding* `0` masqué).
* **Classification CTR :** Le vecteur d'intérêt dynamique obtenu est concaténé à l'embedding global de l'utilisateur et à celui de la vidéo candidate avant de traverser un **MLP** entraîné en **AMP FP16** (~45 s/époque sur Tesla T4) avec cache disque binaire `np.memmap`.

---

## 2. Résultats et Courbes d'Apprentissage

### Performances sur le jeu de validation (`valid.parquet`)

| Modèle / Configuration | Représentation Vidéo (`128-d`) | Meilleur ROC-AUC |
| :--- | :--- | :---: |
| **Baseline Officielle MicroLens** | `item_emb_d128` (fourni) | `0,71134` |
| **DIN Multimodal (Notre approche)** | `item_multimodal_128d.npy` (Fusion GMU) | **`0,71424`** |

L'intégration des représentations multimodales compressées par **GMU** dans l'architecture **DIN** améliore le **ROC-AUC** de validation de **+0,00290** par rapport à la référence officielle (`0,71424` contre `0,71134` dès l'époque 5), tout en conservant un temps d'entraînement d'environ **45 secondes par époque** sur GPU Tesla T4.

### Courbes de convergence — Task 2 (DIN Multimodal CTR)

**Évolution du LogLoss et du ROC-AUC par époque :**

![Courbes LogLoss et ROC-AUC par époque](./training_results_ctr/custom_multimodal/ctr_epoch_metrics.png)

| Perte par itération (`Step Loss`) | Planification du Learning Rate |
| :---: | :---: |
| ![Step Loss](./training_results_ctr/custom_multimodal/ctr_step_loss.png) | ![Learning Rate](./training_results_ctr/custom_multimodal/ctr_learning_rate.png) |

### Courbes de convergence — Task 1 (Encodeur Multimodal GMU)

![Courbes de convergence Task 1](./training_results/epoch_metrics_curves.png)

---

## 3. Structure du Dépôt

```text
microlens-multimodal-ctr/
├── configs/
│   ├── task1_encoder.yaml                  # Hyperparamètres de l'encodeur multimodal (Task 1)
│   └── task2_ctr.yaml                      # Hyperparamètres du modèle DIN CTR (Task 2)
├── data/
│   ├── raw/MicroLens_1M_x2/                # Partitions Parquet officielles (train, valid, test_unlabeled, item_info)
│   ├── processed_ctr/                      # Caches binaires np.memmap (train_*.dat, valid_*.dat, *_meta.npz)
│   └── embeddings/
│       ├── item_multimodal_128d.npy        # Embeddings multimodaux figés (91 718 x 128 — 51 Mo)
│       └── item_info_custom.parquet        # Catalogue enrichi avec les embeddings GMU
├── docs/
│   ├── MultimodalItemEncoder_Training_process.md
│   └── Task 2.md
├── notebooks/                              # Exploration et analyse des résultats
├── scripts/                                # Scripts utilitaires de préparation
├── src/
│   ├── task1_multimodal/
│   │   ├── backbones.py                    # Encodeurs des modalités visuelle, textuelle et métadonnées
│   │   ├── fusion.py                       # Module de fusion Gated Multimodal Unit (GMU)
│   │   ├── train_encoder.py                # Entraînement de l'encodeur Task 1
│   │   └── extract_embeddings.py           # Génération de item_multimodal_128d.npy (51 Mo)
│   ├── task2_ctr/
│   │   ├── dataset.py                      # Dataset PyTorch sur caches binaires np.memmap
│   │   ├── din_model.py                    # Architecture Deep Interest Network (DIN)
│   │   ├── ctr_models.py                   # Variantes de modèles CTR
│   │   ├── feature_eng.py                  # Extraction et préparation des caractéristiques
│   │   ├── train_ctr.py                    # Boucle d'entraînement AMP FP16 et évaluation LogLoss / ROC-AUC
│   │   ├── plot_ctr_results.py             # Tracé des courbes de convergence CTR
│   │   └── ensemble.py                     # Combinaison de modèles pour l'inférence finale
│   └── utils/
│       ├── metrics.py                      # Calcul du ROC-AUC et du LogLoss
│       └── sanity_checks.py                # Vérifications d'alignement et de dimensions
├── training_results/                       # Historique et graphiques de convergence Task 1
└── training_results_ctr/
    └── custom_multimodal/                  # Artefacts du modèle DIN multimodal (Task 2)
        ├── best_din_ctr.pt                 # Poids du meilleur modèle (pic ROC-AUC = 0,71424)
        ├── ctr_training_history.csv        # Métriques d'entraînement époque par époque
        ├── ctr_training_history.json       # Export JSON de l'historique
        ├── ctr_epoch_metrics.png           # Courbes LogLoss & ROC-AUC par époque
        ├── ctr_learning_rate.png           # Évolution du learning rate
        └── ctr_step_loss.png               # Évolution de la perte par pas d'itération
