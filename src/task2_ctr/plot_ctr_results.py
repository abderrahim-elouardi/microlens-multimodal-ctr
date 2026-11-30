import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def set_plot_style():
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        plt.style.use("default")


def load_history_from_dir(run_dir: Path) -> dict | None:
    """Charge l'historique depuis un fichier JSON ou CSV dans run_dir."""
    for jp in [run_dir / "ctr_training_history.json", run_dir / "training_history.json"]:
        if jp.exists():
            with open(jp, "r", encoding="utf-8") as f:
                return json.load(f)

    for cp in [run_dir / "ctr_training_history.csv", run_dir / "training_history.csv"]:
        if cp.exists():
            df = pd.read_csv(cp)
            return {
                "epochs": df["epoch"].tolist(),
                "train_loss": df["train_loss"].tolist(),
                "val_loss": df["val_loss"].tolist(),
                "val_auc": df["val_auc"].tolist(),
                "lr": (
                    df["lr"].tolist()
                    if "lr" in df.columns
                    else (df["learning_rate"].tolist() if "learning_rate" in df.columns else [])
                ),
            }
    return None


def generate_run_figures(history: dict, out_dir: Path, prefix: str = "ctr", run_label: str = "DIN + MLP"):
    """Enregistre toutes les figures directement dans out_dir (training_results_ctr/)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    set_plot_style()

    epochs = history["epochs"]
    train_loss = history["train_loss"]
    val_loss = history["val_loss"]
    val_auc = history["val_auc"]

    # 1. Double graphique : Loss Train vs Valid & ROC-AUC par époque
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=300)

    axes[0].plot(epochs, train_loss, marker="o", linewidth=2.3, color="#2563eb", label="Train Loss (BCE)")
    axes[0].plot(epochs, val_loss, marker="s", linewidth=2.3, color="#ea580c", label="Valid LogLoss")
    axes[0].set_title(f"Loss Train vs Validation — {run_label}", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Époque", fontsize=11)
    axes[0].set_ylabel("LogLoss / BCE", fontsize=11)
    axes[0].set_xticks(epochs)
    axes[0].legend(frameon=True, facecolor="white")

    best_idx = int(np.argmax(val_auc))
    axes[1].plot(epochs, val_auc, marker="o", linewidth=2.4, color="#059669", label="Valid ROC-AUC")
    axes[1].scatter(
        [epochs[best_idx]],
        [val_auc[best_idx]],
        color="#dc2626",
        s=95,
        zorder=5,
        label=f"Meilleur AUC : {val_auc[best_idx]:.5f}",
    )
    for ep, val in zip(epochs, val_auc):
        axes[1].annotate(
            f"{val:.4f}",
            (ep, val),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=9.5,
            fontweight="bold",
        )
    axes[1].set_title(f"ROC-AUC sur valid.parquet — {run_label}", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Époque", fontsize=11)
    axes[1].set_ylabel("ROC-AUC", fontsize=11)
    axes[1].set_xticks(epochs)
    axes[1].legend(frameon=True, facecolor="white", loc="lower right")

    fig.tight_layout()
    epoch_fig_path = out_dir / f"{prefix}_epoch_metrics.png"
    fig.savefig(epoch_fig_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Sauvegardé : {epoch_fig_path}")

    # 2. Courbe détaillée par batch (step_losses)
    if "step_losses" in history and len(history["step_losses"]) > 0:
        step_losses = np.array(history["step_losses"], dtype=np.float32)
        steps = np.arange(1, len(step_losses) + 1)
        window = max(1, min(50, len(step_losses) // 20))
        smooth_losses = np.convolve(step_losses, np.ones(window) / window, mode="valid")

        fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=300)
        ax.plot(steps, step_losses, color="#93c5fd", alpha=0.4, linewidth=0.8, label="Loss par batch (brute)")
        ax.plot(
            steps[window - 1 :],
            smooth_losses,
            color="#1d4ed8",
            linewidth=2.2,
            label=f"Moyenne glissante ({window} steps)",
        )
        for boundary in history.get("epoch_end_steps", [])[:-1]:
            ax.axvline(x=boundary, color="#64748b", linestyle="--", linewidth=1.1, alpha=0.85)

        ax.set_title(f"Convergence BCE Loss par batch — {run_label}", fontsize=13, fontweight="bold")
        ax.set_xlabel("Itérations d'optimisation (Steps)", fontsize=11)
        ax.set_ylabel("BCEWithLogitsLoss", fontsize=11)
        ax.legend(frameon=True, facecolor="white")
        fig.tight_layout()
        step_fig_path = out_dir / f"{prefix}_step_loss.png"
        fig.savefig(step_fig_path, dpi=300)
        plt.close(fig)
        print(f"[OK] Sauvegardé : {step_fig_path}")

    # 3. Courbe du Learning Rate
    if "lr" in history and len(history["lr"]) == len(epochs):
        fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=300)
        ax.plot(epochs, history["lr"], marker="D", linewidth=2.2, color="#7c3aed")
        ax.set_title(f"Planification du Learning Rate — {run_label}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Époque", fontsize=11)
        ax.set_ylabel("Learning Rate", fontsize=11)
        ax.set_xticks(epochs)
        fig.tight_layout()
        lr_fig_path = out_dir / f"{prefix}_learning_rate.png"
        fig.savefig(lr_fig_path, dpi=300)
        plt.close(fig)
        print(f"[OK] Sauvegardé : {lr_fig_path}")


def generate_comparison_figure(histories: dict[str, dict], out_dir: Path):
    """Si plusieurs runs CTR existent, enregistre la comparaison directement dans training_results_ctr/."""
    if len(histories) < 2:
        return

    set_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=300)
    palette = ["#2563eb", "#059669", "#ea580c", "#7c3aed"]

    for idx, (name, hist) in enumerate(histories.items()):
        color = palette[idx % len(palette)]
        axes[0].plot(hist["epochs"], hist["val_loss"], marker="s", linewidth=2.2, color=color, label=name)
        axes[1].plot(
            hist["epochs"],
            hist["val_auc"],
            marker="o",
            linewidth=2.4,
            color=color,
            label=f"{name} (max: {max(hist['val_auc']):.5f})",
        )

    axes[0].set_title("Comparaison Valid LogLoss", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("LogLoss")
    axes[0].legend(frameon=True, facecolor="white")

    axes[1].set_title("Comparaison ROC-AUC sur valid.parquet", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Époque")
    axes[1].set_ylabel("ROC-AUC")
    axes[1].legend(frameon=True, facecolor="white", loc="lower right")

    fig.tight_layout()
    comp_path = out_dir / "ctr_comparison_runs.png"
    fig.savefig(comp_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Sauvegardé : {comp_path}")


def main():
    target_dir = Path("training_results_ctr")
    target_dir.mkdir(parents=True, exist_ok=True)

    # Cherche dans training_results_ctr/ et ses éventuels sous-dossiers
    candidate_dirs = [target_dir] + [p for p in target_dir.rglob("*") if p.is_dir()]
    found_histories = {}

    for d in candidate_dirs:
        hist = load_history_from_dir(d)
        if hist is not None:
            label = d.name if d != target_dir else "ctr"
            found_histories[label] = hist

    # Repli sur la racine uniquement si aucun historique n'est dans training_results_ctr/
    if not found_histories:
        root_hist = load_history_from_dir(Path("."))
        if root_hist is not None:
            found_histories["ctr"] = root_hist

    if not found_histories:
        print("Aucun fichier d'historique (.json ou .csv) trouvé pour la Task 2.")
        return

    single_run = len(found_histories) == 1
    for label, hist in found_histories.items():
        file_prefix = "ctr" if single_run else f"ctr_{label}"
        display_label = "DIN + MLP" if label == "ctr" else f"DIN + MLP ({label})"
        # Enregistrement forcé directement dans training_results_ctr/
        generate_run_figures(hist, out_dir=target_dir, prefix=file_prefix, run_label=display_label)

    generate_comparison_figure(found_histories, out_dir=target_dir)


if __name__ == "__main__":
    main()