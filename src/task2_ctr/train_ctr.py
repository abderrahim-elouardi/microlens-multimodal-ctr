import argparse
import gc
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from sklearn.metrics import log_loss, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from din_model import DINCTRPredictor


def load_item_lookup(item_info_path: str):
    """Charge la matrice 128-d (figée) et les tags depuis item_info_custom.parquet ou item_info.parquet."""
    df = pd.read_parquet(item_info_path, columns=["item_id", "item_tags", "item_emb_d128"])
    num_items = int(df["item_id"].max()) + 1  # 91 718

    emb_matrix = np.zeros((num_items, 128), dtype=np.float32)
    tags_matrix = np.zeros((num_items, 5), dtype=np.int64)

    ids = df["item_id"].to_numpy(dtype=np.int64)
    emb_matrix[ids] = np.stack(df["item_emb_d128"].to_numpy()).astype(np.float32)
    tags_matrix[ids] = np.stack(df["item_tags"].to_numpy()).astype(np.int64)

    emb_matrix[0] = 0.0
    tags_matrix[0] = 0

    num_tags = int(tags_matrix.max()) + 1
    del df
    gc.collect()
    return torch.from_numpy(emb_matrix), torch.from_numpy(tags_matrix), num_tags


def prepare_ctr_memmap(parquet_path: str, prefix: str, cache_dir: str = "data/processed_ctr", has_label: bool = True):
    """Convertit train.parquet ou valid.parquet en fichiers memmap (user_id, item_id, hist_seq, label)."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)

    meta_file = cache / f"{prefix}_meta.npz"
    users_file = cache / f"{prefix}_users.dat"
    targets_file = cache / f"{prefix}_targets.dat"
    hists_file = cache / f"{prefix}_hists.dat"
    labels_file = cache / f"{prefix}_labels.dat"

    ready = meta_file.exists() and users_file.exists() and targets_file.exists() and hists_file.exists()
    if has_label:
        ready = ready and labels_file.exists()

    if ready:
        meta = np.load(meta_file)
        num_rows = int(meta["num_rows"])
        seq_len = int(meta["seq_len"])
        max_user_id = int(meta["max_user_id"])
    else:
        pf = pq.ParquetFile(parquet_path)
        num_rows = pf.metadata.num_rows
        first_batch = next(pf.iter_batches(batch_size=1, columns=["hist_seq"]))
        seq_len = len(first_batch["hist_seq"][0].as_py())

        users_mm = np.memmap(users_file, dtype=np.int32, mode="w+", shape=(num_rows,))
        targets_mm = np.memmap(targets_file, dtype=np.int32, mode="w+", shape=(num_rows,))
        hists_mm = np.memmap(hists_file, dtype=np.int32, mode="w+", shape=(num_rows, seq_len))
        if has_label:
            labels_mm = np.memmap(labels_file, dtype=np.float32, mode="w+", shape=(num_rows,))

        cols = ["user_id", "item_id", "hist_seq"] + (["label"] if has_label else [])
        offset = 0
        max_user_id = 0

        for batch in tqdm(
            pf.iter_batches(batch_size=100_000, columns=cols),
            total=(num_rows // 100_000) + 1,
            desc=f"Cache disque CTR ({prefix})",
        ):
            n = len(batch)
            u_np = batch["user_id"].to_numpy(zero_copy_only=False).astype(np.int32)
            max_user_id = max(max_user_id, int(u_np.max()))

            users_mm[offset : offset + n] = u_np
            targets_mm[offset : offset + n] = batch["item_id"].to_numpy(zero_copy_only=False).astype(np.int32)
            hists_mm[offset : offset + n] = np.asarray(batch["hist_seq"].to_pylist(), dtype=np.int32)
            if has_label:
                labels_mm[offset : offset + n] = batch["label"].to_numpy(zero_copy_only=False).astype(np.float32)
            offset += n

        users_mm.flush()
        targets_mm.flush()
        hists_mm.flush()
        del users_mm, targets_mm, hists_mm
        if has_label:
            labels_mm.flush()
            del labels_mm

        np.savez(meta_file, num_rows=num_rows, seq_len=seq_len, max_user_id=max_user_id)
        gc.collect()

    users = np.memmap(users_file, dtype=np.int32, mode="r", shape=(num_rows,))
    targets = np.memmap(targets_file, dtype=np.int32, mode="r", shape=(num_rows,))
    hists = np.memmap(hists_file, dtype=np.int32, mode="r", shape=(num_rows, seq_len))
    labels = np.memmap(labels_file, dtype=np.float32, mode="r", shape=(num_rows,)) if has_label else None
    return users, targets, hists, labels, max_user_id


class CTRDataset(Dataset):
    def __init__(self, users, targets, hists, labels=None):
        self.users = users
        self.targets = targets
        self.hists = hists
        self.labels = labels

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        if self.labels is not None:
            return self.users[idx], self.targets[idx], self.hists[idx], self.labels[idx]
        return self.users[idx], self.targets[idx], self.hists[idx]


@torch.no_grad()
def evaluate_ctr(model: DINCTRPredictor, loader: DataLoader, device: torch.device):
    model.eval()
    all_preds, all_labels = [], []
    use_amp = device.type == "cuda"

    for users, targets, hists, labels in loader:
        users = users.to(device=device, dtype=torch.long)
        targets = targets.to(device=device, dtype=torch.long)
        hists = hists.to(device=device, dtype=torch.long)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(users, targets, hists)
            probs = torch.sigmoid(logits)

        all_preds.append(probs.float().cpu().numpy())
        all_labels.append(labels.numpy())

    y_true = np.concatenate(all_labels)
    y_pred = np.clip(np.concatenate(all_preds), 1e-7, 1.0 - 1e-7)
    auc = float(roc_auc_score(y_true, y_pred))
    bce = float(log_loss(y_true, y_pred))
    return auc, bce


def save_ctr_plots(history: dict, out_dir: str = "training_results_ctr"):
    res_dir = Path(out_dir)
    res_dir.mkdir(parents=True, exist_ok=True)

    with open(res_dir / "ctr_training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    pd.DataFrame(
        {
            "epoch": history["epochs"],
            "train_loss": history["train_loss"],
            "val_loss": history["val_loss"],
            "val_auc": history["val_auc"],
            "lr": history["lr"],
        }
    ).to_csv(res_dir / "ctr_training_history.csv", index=False)

    plt.style.use("seaborn-v0_8-whitegrid")

    # Graphique 1 : Loss par step
    step_losses = np.array(history["step_losses"], dtype=np.float32)
    steps = np.arange(1, len(step_losses) + 1)
    window = max(1, min(50, len(step_losses) // 20))
    smooth_losses = np.convolve(step_losses, np.ones(window) / window, mode="valid")

    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=300)
    ax.plot(steps, step_losses, color="#93c5fd", alpha=0.4, linewidth=0.8, label="Loss batch (brute)")
    ax.plot(steps[window - 1 :], smooth_losses, color="#1d4ed8", linewidth=2.2, label=f"Moyenne glissante ({window} steps)")
    for b in history["epoch_end_steps"][:-1]:
        ax.axvline(x=b, color="#64748b", linestyle="--", linewidth=1.0)
    ax.set_title("Convergence BCE Loss — Modèle CTR (DIN + MLP)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Itérations (Steps)")
    ax.set_ylabel("BCEWithLogitsLoss")
    ax.legend(frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(res_dir / "ctr_step_loss.png", dpi=300)
    plt.close(fig)

    # Graphique 2 : Train vs Val Loss & AUC officiel sur valid.parquet
    epochs = history["epochs"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)

    axes[0].plot(epochs, history["train_loss"], marker="o", linewidth=2.2, color="#2563eb", label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], marker="s", linewidth=2.2, color="#ea580c", label="Valid LogLoss")
    axes[0].set_title("Loss Train vs Validation officielle", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("LogLoss / BCE")
    axes[0].set_xticks(epochs)
    axes[0].legend(frameon=True, facecolor="white")

    val_aucs = history["val_auc"]
    best_idx = int(np.argmax(val_aucs))
    axes[1].plot(epochs, val_aucs, marker="o", linewidth=2.4, color="#059669", label="Valid ROC-AUC")
    axes[1].scatter(
        [epochs[best_idx]],
        [val_aucs[best_idx]],
        color="#dc2626",
        s=90,
        zorder=5,
        label=f"Meilleur AUC : {val_aucs[best_idx]:.5f}",
    )
    for ep, val in zip(epochs, val_aucs):
        axes[1].annotate(f"{val:.4f}", (ep, val), textcoords="offset points", xytext=(0, 8), ha="center", fontweight="bold")
    axes[1].set_title("ROC-AUC sur valid.parquet", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Époque")
    axes[1].set_ylabel("ROC-AUC")
    axes[1].set_xticks(epochs)
    axes[1].legend(frameon=True, facecolor="white", loc="lower right")

    fig.tight_layout()
    fig.savefig(res_dir / "ctr_epoch_metrics.png", dpi=300)
    plt.close(fig)
    print(f"Résultats et graphiques CTR sauvegardés dans : {res_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="Entraînement du modèle CTR (Task 2 — DIN + MLP)")
    parser.add_argument(
        "--item_info_path",
        type=str,
        default="data/embeddings/item_info_custom.parquet",
        help="Chemin vers item_info_custom.parquet (ou item_info.parquet pour baseline)",
    )
    parser.add_argument("--train_path", type=str, default="data/raw/MicroLens_1M_x2/train.parquet")
    parser.add_argument("--valid_path", type=str, default="data/raw/MicroLens_1M_x2/valid.parquet")
    parser.add_argument("--out_dir", type=str, default="training_results_ctr")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Entraînement Task 2 (DIN + MLP) sur : {device} | Embeddings : {args.item_info_path}")

    # 1. Charger les embeddings 128-d figés et les tags des 91 718 items
    pretrained_embs, item_tags_table, num_tags = load_item_lookup(args.item_info_path)

    # 2. Préparer les données train et valid via memmap
    tr_users, tr_targets, tr_hists, tr_labels, max_tr_user = prepare_ctr_memmap(args.train_path, prefix="train")
    va_users, va_targets, va_hists, va_labels, _ = prepare_ctr_memmap(args.valid_path, prefix="valid")

    num_users = max_tr_user + 1
    print(f"Train : {len(tr_labels):,} lignes | Valid : {len(va_labels):,} lignes | Utilisateurs : {num_users:,}")

    train_loader = DataLoader(
        CTRDataset(tr_users, tr_targets, tr_hists, tr_labels),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    valid_loader = DataLoader(
        CTRDataset(va_users, va_targets, va_hists, va_labels),
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=0,
    )

    # 3. Initialiser le modèle DIN + MLP
    model = DINCTRPredictor(
        pretrained_item_embs=pretrained_embs,
        item_tags_table=item_tags_table,
        num_users=num_users,
        num_tags=num_tags,
        user_dim=32,
        tag_dim=32,
        mlp_dims=(256, 128),
        dropout=0.25,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    history = {
        "epochs": [],
        "train_loss": [],
        "val_loss": [],
        "val_auc": [],
        "lr": [],
        "step_losses": [],
        "epoch_end_steps": [],
    }

    best_auc = 0.0
    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    global_step = 0

    # 4. Boucle d'entraînement
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        current_lr = optimizer.param_groups[0]["lr"]

        pbar = tqdm(train_loader, desc=f"CTR Époque {epoch}/{args.epochs}")
        for users, targets, hists, labels in pbar:
            users = users.to(device=device, dtype=torch.long)
            targets = targets.to(device=device, dtype=torch.long)
            hists = hists.to(device=device, dtype=torch.long)
            labels = labels.to(device=device, dtype=torch.float32)

            optimizer.zero_grad()
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(users, targets, hists)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            loss_val = float(loss.item())
            total_loss += loss_val
            global_step += 1
            history["step_losses"].append(loss_val)
            pbar.set_postfix(loss=f"{loss_val:.4f}")

        scheduler.step()
        val_auc, val_loss = evaluate_ctr(model, valid_loader, device)
        avg_train_loss = total_loss / len(train_loader)

        history["epochs"].append(epoch)
        history["train_loss"].append(float(avg_train_loss))
        history["val_loss"].append(val_loss)
        history["val_auc"].append(val_auc)
        history["lr"].append(float(current_lr))
        history["epoch_end_steps"].append(global_step)

        print(
            f"Époque {epoch} | Train Loss : {avg_train_loss:.4f} | "
            f"Valid LogLoss : {val_loss:.4f} | Valid ROC-AUC : {val_auc:.5f}"
        )

        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(model.state_dict(), out_path / "best_din_ctr.pt")

    print(f"Entraînement CTR terminé — Meilleur ROC-AUC sur valid.parquet : {best_auc:.5f}")
    save_ctr_plots(history, out_dir=args.out_dir)


if __name__ == "__main__":
    main()