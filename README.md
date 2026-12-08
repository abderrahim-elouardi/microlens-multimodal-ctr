# MicroLens-1M — Prédiction de CTR Multimodale et Sensible à la Récence (`microlens-multimodal-ctr`)

> 🎥 **Vidéo de présentation :** [Voir la présentation du projet (Architecture, Méthodologie & Résultats)](https://VOTRE_LIEN_VIDEO_ICI)

Pipeline complet de recommandation vidéo personnalisée à grande échelle sur le benchmark **MicroLens-1M** (`MicroLens_1M_x2`, **6,15 millions** d'interactions et **91 717** vidéos), conçu pour fonctionner efficacement sur un seul GPU **Tesla T4** grâce à une architecture découplée et à l'entraînement en précision mixte (**AMP FP16**).

---

## 1. Architecture Découplée (Task 1 & Task 2)

Afin de éviter les goulots d'étranglement mémoire et d'accélérer l'entraînement du modèle de clic (CTR), le système sépare l'extraction de représentations multimodales de la modélisation comportementale séquentielle :

### Task 1 — Encodage Multimodal par Fusion Gated (`src/task1_multimodal/`)
* **Entrées brutes (`591 Mo`) :** Descripteurs visuels **CLIP-RN50** (`1024-d`), descripteurs textuels **BERT** (`768-d`), tags thématiques (`5` par vidéo) et signaux d'engagement (`likes`, `views`).
* **Compression (`51 Mo`) :** Une unité de fusion multimodale (**GMU — *Gated Multimodal Unit***) projette et aligne ces modalités dans un espace latent compact de **128 dimensions** (`data/embeddings/item_multimodal_128d.npy`, matrice `(91 718, 128)` avec l'indice `0` réservé au *padding*).

### Task 2 — Attention Locale DIN Sensible à la Récence (`src/task2_ctr/`)
* **Réutilisation figée :** La table d'embeddings multimodaux de **51 Mo** issue de la Task 1 est chargée avec `freeze=True`.
* **Modélisation temporelle légère (`TemporalDINRecommender`) :** Dans `MicroLens_1M_x2`, chaque interaction fournit l'historique `hist_seq` des **50 dernières vidéos** triées chronologiquement (de la plus ancienne à l'indice `0` à la plus récente à l'indice `49`, avec *left-padding* `0`). Le modèle calcule la **distance séquentielle relative** $\Delta k_i = 49 - i$ à la volée sur GPU et la discrétise en **5 tranches de récence** associées à un embedding apprenable de dimension `16` (`96` paramètres supplémentaires seulement) :

| Tranche (`bucket`) | Distance séquentielle $\Delta k_i$ | Interprétation comportementale |
| :---: | :--- | :--- |
| `0` | *Left-padding* (`hist_id == 0`) | Position vide (historique $< 50$ vidéos) |
| `1` | $0 \le \Delta k_i \le 1$ | Visionnage immédiat (1 à 2 vidéos précédentes) |
| `2` | $2 \le \Delta k_i \le 5$ | Très récent (même micro-session) |
| `3` | $6 \le \Delta k_i \le 15$ | Session active |
| `4` | $16 \le \Delta k_i \le 30$ | Session antérieure récente |
| `5` | $\Delta k_i > 30$ | Historique plus ancien |

* **Préservation du parallélisme GPU :** L'injection de l'embedding de récence directement dans `TimeAwareActivationUnit` permet de pondérer simultanément les 50 vidéos par opérations matricielles (~45 s/époque sur Tesla T4), sans la latence séquentielle des réseaux récurrents (`DIEN`) ou de *Self-Attention* complète (`TiSASRec`).

---

## 2. Structure du Dépôt

```text
microlens-multimodal-ctr/
├── configs/
│   ├── task1_encoder.yaml                  # Hyperparamètres de l'encodeur multimodal (Task 1)
│   └── task2_ctr.yaml                      # Hyperparamètres du modèle CTR (Task 2)
├── data/
│   ├── raw/MicroLens_1M_x2/                # Partitions Parquet officielles (train, valid, test_unlabeled, item_info)
│   ├── processed_ctr/                      # Caches binaires np.memmap (train_*.dat, valid_*.dat, *_meta.npz)
│   └── embeddings/
│       ├── item_multimodal_128d.npy        # Embeddings multimodaux figés (91 718 x 128 — 51 Mo)
│       └── item_info_custom.parquet        # Catalogue enrichi avec les embeddings GMU
├── src/
│   ├── task1_multimodal/                   # Backbones, fusion GMU, entraînement et extraction Task 1
│   ├── task2_ctr/
│   │   ├── dataset.py                      # Chargement mémoire-efficace des séquences CTR
│   │   ├── din_model.py                    # Architecture DIN standard (baseline)
│   │   ├── train_ctr.py                    # Script d'entraînement du DIN standard
│   │   ├── temporal_din.py                 # compute_recency_buckets, TimeAwareActivationUnit & TemporalDIN
│   │   ├── train_task2.py                  # Entraînement AMP FP16, calcul LogLoss/ROC-AUC et génération des graphes
│   │   └── plot_ctr_results.py             # Visualisation comparative des métriques CTR
│   └── utils/                              # Calcul des métriques et vérifications de cohérence
├── tests/
│   └── test_temporal_din.py                # Test unitaire de bout en bout (embeddings, left-padding, AMP FP16)
├── training_results/                       # Historique et courbes de convergence Task 1
└── training_results_ctr/
    ├── custom_multimodal/                  # Résultats DIN standard (best_din_ctr.pt — AUC : 0,71424)
    └── temporal_din/                       # Résultats Temporal DIN (checkpoint, CSV, JSON et courbes PNG)
