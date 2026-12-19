"""Comparison table, matched scores, handoff checks and local chart."""

import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np

LABELS = {
    "none": "No embedding",
    "random": "Random init",
    "handcrafted": "Handcrafted",
    "real": "Frozen MAE",
}


def save_rows(path, records):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def report(stats, paired, stages, issues, manifest):
    import matplotlib.pyplot as plt

    root = Path("report") / time.strftime("%Y%m%d_%H%M%S")
    root.mkdir(parents=True, exist_ok=False)
    save_rows(root / "comparison.csv", stats)
    save_rows(root / "paired.csv", paired)
    if stages:
        save_rows(root / "stage_checks.csv", stages)
    (root / "provenance.json").write_text(json.dumps(manifest, indent=2))
    (root / "notes.txt").write_text(
        "Frozen inputs, same composed city, city seed 0. Three PPO seeds, 8 updates each.\n"
        "Synthetic proxy rewards. In-sample evaluation. Scores are comparable within each stage only.\n"
        "The map uses real EuroSAT patches selected by synthetic classes, not a real mapped city.\n"
        "Stages 3 and 4 use fixed interface tests, not learned policies.\n"
        "No-embedding models retain infrastructure features. Handcrafted inputs are image-based.\n"
        "Random encoder seed is fixed at 0. Error bars are population standard deviations.\n"
        + "\n".join(issues),
        encoding="utf-8",
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for ax, stage in zip(axes, ("zoning", "transit")):
        keys = list(LABELS)
        for i, model in enumerate(("mlp", "gnn")):
            values = [
                next(r for r in stats if (r["input"], r["stage"], r["model"]) == (key, stage, model))
                for key in keys
            ]
            ax.bar(
                np.arange(len(keys)) + (i - 0.5) * 0.35,
                [r["mean"] for r in values],
                0.34,
                yerr=[r["std"] for r in values],
                capsize=4,
                label=model.upper(),
                color=["#167b74", "#5c54a3"][i],
            )
        rand = np.mean([r["paired_random"] for r in paired if r["stage"] == stage])
        ax.axhline(rand, ls="--", color="#7d4751", label="Random policy (3 seeds)")
        ax.set_xticks(range(4), [LABELS[k] for k in keys], rotation=12)
        ax.set_title(stage.title())
        ax.set_ylabel("Mean episode reward")
        ax.legend(fontsize=8)
    fig.suptitle("City 0  |  Synthetic rewards  |  3 training seeds")
    fig.savefig(root / "comparison.png", dpi=160)
    plt.close(fig)
    for source in LABELS:
        for file in ("curves.png", "summary.csv", "integrated.csv"):
            if file == "integrated.csv" and not any(row["input"] == source for row in stages):
                continue
            src = Path("runs") / source / file
            if src.is_file():
                shutil.copyfile(src, root / (source + "_" + file))
    print((root / "comparison.csv").read_text())
    print("Full local results:", root.resolve())
    return root
