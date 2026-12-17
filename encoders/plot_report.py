"""Generate Member 1 report figures from MAE logs and linear probe outputs.

Run from the project root:
    python -m encoders.plot_report --mae-dir outputs/mae
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _is_float(val: str) -> bool:
    try:
        float(val)
        return True
    except ValueError:
        return False


def plot_loss_curve(log_path: Path, out_path: Path) -> None:
    """Plot MAE training and validation loss curves from log.csv."""
    if not log_path.exists():
        print(f"[skip] {log_path} not found")
        return

    with log_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            print(f"[skip] {log_path} has no header")
            return
        fields = [c.strip() for c in reader.fieldnames]
        rows = list(reader)

    def find_col(keywords: tuple[str, ...]) -> str | None:
        for col in fields:
            low = col.lower()
            if all(k in low for k in keywords):
                return col
        return None

    epoch_col = find_col(("epoch",))
    train_col = find_col(("train", "loss")) or find_col(("train",))
    val_col = find_col(("val", "loss")) or find_col(("val",))

    if not (epoch_col and train_col and val_col):
        print(f"[skip] Could not identify epoch/train/val columns in {fields}")
        return

    epochs = [float(r[epoch_col]) for r in rows if r.get(epoch_col)]
    train_loss = [float(r[train_col]) for r in rows if r.get(train_col)]
    val_loss = [float(r[val_col]) for r in rows if r.get(val_col)]

    best_idx = int(np.argmin(val_loss))
    best_ep, best_val = epochs[best_idx], val_loss[best_idx]

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=160)
    ax.plot(epochs, train_loss, label="Train loss", linewidth=1.8)
    ax.plot(epochs, val_loss, label="Validation loss", linewidth=1.8)
    ax.scatter([best_ep], [best_val], color="tab:red", zorder=5,
               label=f"Best val: {best_val:.4f} (ep {int(best_ep)})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Reconstruction Loss")
    ax.set_title("MAE Pretraining Convergence (EuroSAT)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"saved {out_path}")


def plot_probe_per_class(probe_path: Path, out_path: Path) -> list[str]:
    """Plot 4-way per-class linear probe accuracy comparison."""
    with probe_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    variants = [k for k in ("ssl", "handcrafted", "random", "color") if k in data]
    classes = sorted(data[variants[0]]["per_class_acc"].keys())

    x = np.arange(len(classes))
    width = 0.8 / max(len(variants), 1)

    labels_map = {
        "ssl": f"Pretrained MAE ({data['ssl']['overall_acc']*100:.1f}%)",
        "handcrafted": f"Handcrafted 64 ({data['handcrafted']['overall_acc']*100:.1f}%)" if "handcrafted" in data else "Handcrafted",
        "random": f"Random-Init ({data['random']['overall_acc']*100:.1f}%)",
        "color": f"Color Stats 6 ({data['color']['overall_acc']*100:.1f}%)",
    }

    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=160)
    for idx, var in enumerate(variants):
        scores = [data[var]["per_class_acc"][c] * 100.0 for c in classes]
        offset = (idx - (len(variants) - 1) / 2.0) * width
        ax.bar(x + offset, scores, width, label=labels_map.get(var, var))

    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=28, ha="right")
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("EuroSAT Linear Probe Per-Class Accuracy Across Feature Sets")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"saved {out_path}")
    return classes


def plot_confusion_matrix(csv_path: Path, classes: list[str], out_path: Path) -> None:
    """Plot row-normalized and count-annotated SSL confusion matrix heatmap."""
    if not csv_path.exists():
        print(f"[skip] {csv_path} not found")
        return

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        raw_rows = [row for row in csv.reader(f) if row]

    labels = list(classes)
    start_row = 0
    start_col = 0

    # Handle optional header row and/or label column
    if raw_rows and not all(_is_float(x) for x in raw_rows[0]):
        header = [c.strip() for c in raw_rows[0]]
        start_row = 1
        if len(header) == len(raw_rows) and header[0] == "":
            labels = header[1:]
            start_col = 1
        elif len(header) == len(raw_rows) - 1:
            labels = header

    if raw_rows[start_row] and not _is_float(raw_rows[start_row][0]):
        start_col = 1
        labels = [r[0].strip() for r in raw_rows[start_row:]]

    cm = np.array(
        [[float(v) for v in r[start_col:]] for r in raw_rows[start_row:]],
        dtype=np.float64,
    )
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)

    if len(labels) != cm.shape[0]:
        labels = [f"C{i}" for i in range(cm.shape[0])]

    fig, ax = plt.subplots(figsize=(8.2, 7.2), dpi=160)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-Normalized Recall")

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title("Pretrained MAE Linear Probe Confusion Matrix (Counts)")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            count = int(round(cm[i, j]))
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, str(count), ha="center", va="center", color=color, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Member 1 report plots.")
    parser.add_argument("--mae-dir", type=Path, default=Path("outputs/mae"))
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or (args.mae_dir / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_loss_curve(args.mae_dir / "log.csv", out_dir / "mae_loss_curve.png")
    classes = plot_probe_per_class(
        args.mae_dir / "probe_results.json", out_dir / "probe_per_class.png"
    )
    plot_confusion_matrix(
        args.mae_dir / "probe_confusion_ssl.csv",
        classes,
        out_dir / "probe_confusion_ssl.png",
    )


if __name__ == "__main__":
    main()
