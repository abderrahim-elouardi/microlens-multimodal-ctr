import gc
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from fusion import MultimodalItemEncoder


def load_item_tables(raw_path: str, info_path: str, device: torch.device):
    """Aligne toutes les features des items sur les indices 0..91717 (0 = padding)."""
    raw_df = pd.read_parquet(
        raw_path,
        columns=["item_id", "img_emb_CLIPRN50", "txt_emb_BERT", "likes_level", "views_level"],
    )
    info_df = pd.read_parquet(info_path, columns=["item_id", "item_tags"])
    num_items = len(info_df)  # 91 718

    img_arr = np.zeros((num_items, 1024), dtype=np.float32)
    txt_arr = np.zeros((num_items, 768), dtype=np.float32)
    likes_arr = np.zeros(num_items, dtype=np.int64)
    views_arr = np.zeros(num_items, dtype=np.int64)
    tags_arr = np.zeros((num_items, 5), dtype=np.int64)

    raw_ids = raw_df["item_id"].to_numpy(dtype=np.int64)
    img_arr[raw_ids] = np.stack(raw_df["img_emb_CLIPRN50"].to_numpy()).astype(np.float32)
    txt_arr[raw_ids] = np.stack(raw_df["txt_emb_BERT"].to_numpy()).astype(np.float32)
    likes_arr[raw_ids] = raw_df["likes_level"].to_numpy(dtype=np.int64)
    views_arr[raw_ids] = raw_df["views_level"].to_numpy(dtype=np.int64)

    info_ids = info_df["item_id"].to_numpy(dtype=np.int64)
    tags_arr[info_ids] = np.stack(info_df["item_tags"].to_numpy()).astype(np.int64)

    tags_arr[0] = 0
    likes_arr[0] = 0
    views_arr[0] = 0

    tables = {
        "img": torch.from_numpy(img_arr).to(device),
        "txt": torch.from_numpy(txt_arr).to(device),
        "tags": torch.from_numpy(tags_arr).to(device),
        "likes": torch.from_numpy(likes_arr).to(device),
        "views": torch.from_numpy(views_arr).to(device),
    }
    meta = {
        "num_items": num_items,
        "num_tags": int(tags_arr.max()) + 1,
        "num_levels": max(int(likes_arr.max()), int(views_arr.max())) + 1,
    }
    del raw_df, info_df
    gc.collect()
    return tables, meta


def prepare_interactions_memmap(train_path: str, cache_dir: str = "data/processed"):
    """Convertit train.parquet en fichiers memmap sur disque sans saturer la RAM."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)

    meta_file = cache / "train_memmap_meta.npz"
    targets_file = cache / "targets.dat"
    hists_file = cache / "hists.dat"
    labels_file = cache / "labels.dat"

    if meta_file.exists() and targets_file.exists() and hists_file.exists() and labels_file.exists():
        meta = np.load(meta_file)
        num_rows = int(meta["num_rows"])
        seq_len = int(meta["seq_len"])
    else:
        pf = pq.ParquetFile(train_path)
        num_rows = pf.metadata.num_rows
        first_batch = next(pf.iter_batches(batch_size=1, columns=["hist_seq"]))
        seq_len = len(first_batch["hist_seq"][0].as_py())

        targets_mm = np.memmap(targets_file, dtype=np.int32, mode="w+", shape=(num_rows,))
        hists_mm = np.memmap(hists_file, dtype=np.int32, mode="w+", shape=(num_rows, seq_len))
        labels_mm = np.memmap(labels_file, dtype=np.float32, mode="w+", shape=(num_rows,))

        offset = 0
        for batch in tqdm(
            pf.iter_batches(batch_size=100_000, columns=["item_id", "hist_seq", "label"]),
            total=(num_rows // 100_000) + 1,
            desc="Préparation cache disque (1 seule fois)",
        ):
            n = len(batch)
            targets_mm[offset : offset + n] = batch["item_id"].to_numpy(zero_copy_only=False).astype(np.int32)
            labels_mm[offset : offset + n] = batch["label"].to_numpy(zero_copy_only=False).astype(np.float32)
            hists_mm[offset : offset + n] = np.asarray(batch["hist_seq"].to_pylist(), dtype=np.int32)
            offset += n

        targets_mm.flush()
        hists_mm.flush()
        labels_mm.flush()
        np.savez(meta_file, num_rows=num_rows, seq_len=seq_len)
        del targets_mm, hists_mm, labels_mm
        gc.collect()

    targets = np.memmap(targets_file, dtype=np.int32, mode="r", shape=(num_rows,))
    hists = np.memmap(hists_file, dtype=np.int32, mode="r", shape=(num_rows, seq_len))
    labels = np.memmap(labels_file, dtype=np.float32, mode="r", shape=(num_rows,))
    return targets, hists, labels


class InteractionDataset(Dataset):
    def __init__(self, target_items, hist_seqs, labels):
        self.target_items = target_items
        self.hist_seqs = hist_seqs
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.target_items[idx], self.hist_seqs[idx], self.labels[idx]


class TwoTowerProxy(nn.Module):
    def __init__(self, item_encoder: MultimodalItemEncoder, temperature: float = 0.1):
        super().__init__()
        self.item_encoder = item_encoder
        self.temperature = temperature

    def forward(self, target_ids: torch.Tensor, hist_ids: torch.Tensor, item_tables: dict):
        all_ids = torch.cat([target_ids.unsqueeze(1), hist_ids], dim=1)
        unique_ids, inverse_idx = torch.unique(all_ids, return_inverse=True)

        unique_embs = self.item_encoder(
            item_tables["img"][unique_ids],
            item_tables["txt"][unique_ids],
            item_tables["tags"][unique_ids],
            item_tables["likes"][unique_ids],
            item_tables["views"][unique_ids],
        )
        unique_embs = torch.where(
            (unique_ids == 0).unsqueeze(-1),
            torch.zeros_like(unique_embs),
            unique_embs,
        )

        batch_embs = unique_embs[inverse_idx]
        target_emb = batch_embs[:, 0, :]
        hist_emb = batch_embs[:, 1:, :]

        mask = (hist_ids != 0).unsqueeze(-1).float()
        user_emb = (hist_emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        user_emb = F.normalize(user_emb, p=2, dim=-1)

        return (user_emb * target_emb).sum(dim=-1) / self.temperature


@torch.no_grad()
def evaluate_epoch(model: TwoTowerProxy, loader: DataLoader, item_tables: dict, device: torch.device) -> float:
    model.eval()
    all_preds, all_labels = [], []
    for target_ids, hist_ids, labels in loader:
        target_ids = target_ids.to(device=device, dtype=torch.long)
        hist_ids = hist_ids.to(device=device, dtype=torch.long)
        logits = model(target_ids, hist_ids, item_tables)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_preds.append(probs)
        all_labels.append(labels.numpy())
    return roc_auc_score(np.concatenate(all_labels), np.concatenate(all_preds))


@torch.no_grad()
def export_embeddings(
    encoder: MultimodalItemEncoder,
    item_tables: dict,
    num_items: int,
    info_path: str,
    out_dir: str = "data/embeddings",
    batch_size: int = 4096,
):
    encoder.eval()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    device = item_tables["img"].device
    all_embs = np.zeros((num_items, 128), dtype=np.float32)

    for start in range(1, num_items, batch_size):
        end = min(start + batch_size, num_items)
        idx = torch.arange(start, end, device=device)
        embs = encoder(
            item_tables["img"][idx],
            item_tables["txt"][idx],
            item_tables["tags"][idx],
            item_tables["likes"][idx],
            item_tables["views"][idx],
        )
        all_embs[start:end] = embs.cpu().numpy()

    npy_path = Path(out_dir) / "item_multimodal_128d.npy"
    np.save(npy_path, all_embs)

    item_info = pd.read_parquet(info_path)
    item_info["item_emb_d128"] = list(all_embs)
    parquet_out = Path(out_dir) / "item_info_custom.parquet"
    item_info.to_parquet(parquet_out, index=False)
    print(f"Embeddings exportés : {npy_path} et {parquet_out}")


def main():
    RAW_PATH = "data/raw/MicroLens_1M_x2/item_raw_feature.parquet"
    INFO_PATH = "data/raw/MicroLens_1M_x2/item_info.parquet"
    TRAIN_PATH = "data/raw/MicroLens_1M_x2/train.parquet"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Entraînement sur : {device}")

    # Paramètres adaptés automatiquement selon CPU ou GPU
    if device.type == "cuda":
        BATCH_SIZE = 4096
        EPOCHS = 3
        MAX_TRAIN_SAMPLES = None  # Toutes les 5.85M lignes
    else:
        BATCH_SIZE = 2048
        EPOCHS = 2
        MAX_TRAIN_SAMPLES = 1_200_000  # 1.2M lignes récentes pour un calcul rapide sur CPU

    LR = 1e-3
    WEIGHT_DECAY = 1e-4

    # 1. Charger les tables d'attributs des 91 718 items
    item_tables, meta = load_item_tables(RAW_PATH, INFO_PATH, device)

    # 2. Préparer les interactions via memmap (faible empreinte RAM)
    targets, hists, labels = prepare_interactions_memmap(TRAIN_PATH)

    split_idx = int(len(labels) * 0.95)
    train_start = max(0, split_idx - MAX_TRAIN_SAMPLES) if MAX_TRAIN_SAMPLES else 0

    train_ds = InteractionDataset(targets[train_start:split_idx], hists[train_start:split_idx], labels[train_start:split_idx])
    val_ds = InteractionDataset(targets[split_idx:], hists[split_idx:], labels[split_idx:])
    print(f"Exemples d'entraînement : {len(train_ds):,} | Validation interne : {len(val_ds):,}")

    # num_workers=0 est indispensable sous Windows pour éviter la duplication mémoire
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE * 2, shuffle=False, num_workers=0)

    # 3. Initialiser l'encodeur et le modèle Two-Tower
    encoder = MultimodalItemEncoder(
        img_dim=1024,
        txt_dim=768,
        num_tags=meta["num_tags"],
        num_levels=meta["num_levels"],
        hidden_dim=256,
        out_dim=128,
        dropout=0.2,
    ).to(device)

    model = TwoTowerProxy(encoder, temperature=0.1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.BCEWithLogitsLoss()

    best_auc = 0.0
    best_state = None

    # 4. Boucle d'entraînement
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Époque {epoch}/{EPOCHS}")
        for target_ids, hist_ids, batch_labels in pbar:
            target_ids = target_ids.to(device=device, dtype=torch.long)
            hist_ids = hist_ids.to(device=device, dtype=torch.long)
            batch_labels = batch_labels.to(device=device, dtype=torch.float32)

            optimizer.zero_grad()
            logits = model(target_ids, hist_ids, item_tables)
            loss = criterion(logits, batch_labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        val_auc = evaluate_epoch(model, val_loader, item_tables, device)
        avg_loss = total_loss / len(train_loader)
        print(f"Époque {epoch} | Loss moyenne : {avg_loss:.4f} | AUC Validation interne : {val_auc:.5f}")

        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {k: v.cpu() for k, v in encoder.state_dict().items()}

    # 5. Exporter les meilleurs vecteurs 128-d figés
    encoder.load_state_dict(best_state)
    export_embeddings(encoder, item_tables, meta["num_items"], INFO_PATH)


if __name__ == "__main__":
    main()