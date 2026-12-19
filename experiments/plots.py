"""Plotting helpers that read exclusively from logged CSV files."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Expected logged CSV file at {p}")
    with p.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_bar_with_errorbars(
    summary_csv: str | Path,
    out_path: str | Path,
    title: str,
    stage_filter: str | None = None,
    group_col: str = "policy_name",
    value_col: str = "return_mean",
    err_col: str = "return_std",
    ylabel: str = "Episode Return (mean +/- std)",
) -> Path:
    """Render a bar chart with error bars strictly from an aggregated summary CSV."""
    rows = _read_csv(summary_csv)
    if stage_filter is not None:
        rows = [r for r in rows if r.get("stage") == stage_filter]
    if not rows:
        raise ValueError(f"No rows found in {summary_csv} (stage_filter={stage_filter!r}).")

    labels = [r[group_col] for r in rows]
    means = [float(r[value_col]) for r in rows]
    stds = [float(r[err_col]) for r in rows]
    data_labels = sorted({r.get("data_label", "unknown") for r in rows})
    label_tag = ",".join(data_labels)
    n_seeds = sorted({r.get("n_seeds", "?") for r in rows})

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    palette = ["#4c78a8", "#2b5c8f", "#f58518", "#e45756", "#54a24b", "#72b7b2"]
    colors = [palette[i % len(palette)] for i in range(len(labels))]
    bars = ax.bar(labels, means, yerr=stds, capsize=5, color=colors, edgecolor="#222222", linewidth=0.5)
    ax.set_ylabel(f"{ylabel} [n_seeds={','.join(n_seeds)}]")
    ax.set_title(f"{title} [{label_tag}]")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.xticks(rotation=15, ha="right")

    y_span = max(0.2, (max(means) + max(stds)) - min(0.0, min(means)))
    offset = 0.02 * y_span
    for bar, m, sd in zip(bars, means, stds):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            m + sd + offset,
            f"{m:.2f} +/- {sd:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.text(
        0.01, 0.01, f"Source log: {Path(summary_csv).name}", fontsize=7, color="#555555"
    )
    plt.tight_layout(rect=(0.0, 0.03, 1.0, 1.0))

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(dest, dpi=150)
    plt.close(fig)
    return dest


def plot_learning_curves(
    curve_csv: str | Path,
    out_path: str | Path,
    title: str,
    x_col: str = "env_step",
    y_col: str = "eval_return",
    variant_col: str = "variant",
    ylabel: str = "Evaluation Return (mean +/- std)",
) -> Path:
    """Plot mean +/- std learning curves across seeds strictly from a logged curve CSV.

    Expected CSV columns: variant, seed, env_step, eval_return, data_label.
    """
    rows = _read_csv(curve_csv)
    if not rows:
        raise ValueError(f"No rows found in {curve_csv}.")

    # Bucket values as variant -> step -> list of seed values
    buckets: dict[str, dict[float, list[float]]] = defaultdict(lambda: defaultdict(list))
    data_labels: set[str] = set()
    seeds_seen: set[str] = set()
    for r in rows:
        variant = r[variant_col]
        step = float(r[x_col])
        val = float(r[y_col])
        buckets[variant][step].append(val)
        data_labels.add(r.get("data_label", "unknown"))
        seeds_seen.add(r.get("seed", "?"))

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for variant in sorted(buckets.keys()):
        steps = np.array(sorted(buckets[variant].keys()), dtype=np.float64)
        means = np.array([np.mean(buckets[variant][s]) for s in steps], dtype=np.float64)
        stds = np.array([np.std(buckets[variant][s], ddof=0) for s in steps], dtype=np.float64)
        line = ax.plot(steps, means, marker="o", markersize=3, linewidth=2.0, label=variant)[0]
        ax.fill_between(steps, means - stds, means + stds, color=line.get_color(), alpha=0.2)

    ax.set_xlabel(x_col.replace("_", " ").title())
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title} [{','.join(sorted(data_labels))}, {len(seeds_seen)} seeds]")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best", frameon=True)

    fig.text(
        0.01, 0.01, f"Source log: {Path(curve_csv).name}", fontsize=7, color="#555555"
    )
    plt.tight_layout(rect=(0.0, 0.03, 1.0, 1.0))

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(dest, dpi=150)
    plt.close(fig)
    return dest
