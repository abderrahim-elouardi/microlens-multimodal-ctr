import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def evaluate_task1_embeddings(
    custom_emb_path: str,
    item_info_path: str = "data/raw/MicroLens_1M_x2/item_info.parquet",
    item_raw_path: str = "data/raw/MicroLens_1M_x2/item_raw_feature.parquet",
    train_path: str = "data/raw/MicroLens_1M_x2/train.parquet",
    val_samples: int = 50000,
):
    print("=== 1. AUDIT GÉOMÉTRIQUE ===")
    emb = np.load(custom_emb_path).astype(np.float32)
    assert emb.shape == (91718, 128), f"Mauvaise dimension : {emb.shape}"
    assert not np.isnan(emb).any() and not np.isinf(emb).any(), "Présence de NaN ou Inf !"
    assert np.allclose(emb[0], 0.0), "La ligne 0 (padding) doit être strictement à zéro !"

    norms = np.linalg.norm(emb[1:], axis=1)
    dim_stds = emb[1:].std(axis=0)

    # Similarité cosinus moyenne sur 5000 paires aléatoires
    rng = np.random.default_rng(42)
    idx_a = rng.integers(1, 91718, size=5000)
    idx_b = rng.integers(1, 91718, size=5000)
    emb_normed = emb[1:] / np.clip(norms[:, None], 1e-8, None)
    random_cos = (emb_normed[idx_a - 1] * emb_normed[idx_b - 1]).sum(axis=1).mean()

    print(f"Norme L2 moyenne (items 1..N) : {norms.mean():.4f} (min={norms.min():.4f}, max={norms.max():.4f})")
    print(f"Écart-type min/max sur les 128 dims : {dim_stds.min():.4f} / {dim_stds.max():.4f}")
    print(f"Similarité cosinus aléatoire moyenne : {random_cos:.4f} (cible : proche de 0.0)")

    print("\n=== 2. DUEL AUC CONTRE LA BASELINE OFFICIELLE ===")
    item_info = pd.read_parquet(item_info_path, columns=["item_emb_d128"])
    base_emb = np.stack(item_info["item_emb_d128"].to_numpy()).astype(np.float32)

    # Échantillon de fin de train.parquet (non vu si tu entraînes sur les 95% premiers)
    df_val = pd.read_parquet(train_path, columns=["item_id", "hist_seq", "label"]).tail(val_samples)
    targets = df_val["item_id"].to_numpy()
    hists = np.stack(df_val["hist_seq"].to_numpy())
    labels = df_val["label"].to_numpy()

    def compute_proxy_auc(matrix: np.ndarray) -> float:
        # Normalisation L2 (indispensable car la baseline PCA n'est pas normalisée)
        norms_m = np.linalg.norm(matrix, axis=1, keepdims=True)
        m_norm = np.where(norms_m > 0, matrix / np.clip(norms_m, 1e-8, None), 0.0)

        target_vecs = m_norm[targets]                 # [N, 128]
        hist_vecs = m_norm[hists]                     # [N, L, 128]
        mask = (hists != 0)[:, :, None].astype(np.float32)
        user_vecs = (hist_vecs * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1.0, None)
        user_norms = np.linalg.norm(user_vecs, axis=1, keepdims=True)
        user_vecs = np.where(user_norms > 0, user_vecs / np.clip(user_norms, 1e-8, None), 0.0)

        scores = (user_vecs * target_vecs).sum(axis=1)
        return roc_auc_score(labels, scores)

    auc_baseline = compute_proxy_auc(base_emb)
    auc_custom = compute_proxy_auc(emb)
    print(f"AUC Proxy Baseline (item_emb_d128) : {auc_baseline:.5f}")
    print(f"AUC Proxy Ton Encodeur (128-d)     : {auc_custom:.5f} ({auc_custom - auc_baseline:+.5f})")

    print("\n=== 3. CONTRÔLE QUALITATIF (PLUS PROCHES VOISINS) ===")
    raw_df = pd.read_parquet(item_raw_path, columns=["item_id", "item_title", "item_tags"]).set_index("item_id")
    for query_id in [1, 100, 1000]:
        sims = emb_normed @ emb_normed[query_id - 1]
        top_ids = np.argsort(-sims)[:4] + 1  # +1 car index 0 de emb_normed = item_id 1
        print(f"\nVidéo requête [{query_id}] : {raw_df.loc[query_id, 'item_title'][:80]}")
        for rank_id in top_ids[1:]:
            print(f"  -> Voisin [{rank_id}] (cos={sims[rank_id - 1]:.3f}) : {raw_df.loc[rank_id, 'item_title'][:75]}")


if __name__ == "__main__":
    evaluate_task1_embeddings("data/embeddings/item_multimodal_128d.npy")