"""Seed control, CSV/JSONL logging, and mean +/- std aggregation across seeds."""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from experiments.config import ExperimentConfig, get_grid_settings, make_run_key

RUN_CSV_FIELDS = (
    "run_key",
    "timestamp_utc",
    "experiment_name",
    "stage",
    "policy_name",
    "data_label",
    "embedding_source",
    "encoder_mode",
    "policy_arch",
    "coupling",
    "seed",
    "episode_return",
    "episode_steps",
    "H",
    "W",
    "T",
    "C",
    "D",
    "metrics_json",
)

SUMMARY_CSV_FIELDS = (
    "experiment_name",
    "stage",
    "policy_name",
    "data_label",
    "embedding_source",
    "encoder_mode",
    "policy_arch",
    "coupling",
    "n_seeds",
    "return_mean",
    "return_std",
    "metrics_summary_json",
)

DEFAULT_GROUP_KEYS = (
    "experiment_name",
    "stage",
    "policy_name",
    "data_label",
    "embedding_source",
    "encoder_mode",
    "policy_arch",
    "coupling",
)


def seed_everything(seed: int) -> None:
    """Fix Python, NumPy, and (if installed) PyTorch RNG seeds."""
    seed_int = int(seed)
    random.seed(seed_int)
    np.random.seed(seed_int)
    try:
        import torch

        torch.manual_seed(seed_int)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed_int)
    except ImportError:
        pass


def append_run_record(
    cfg: ExperimentConfig,
    seed: int,
    episode_return: float,
    episode_steps: int,
    metrics: dict[str, float],
    csv_path: str | Path,
    jsonl_path: str | Path,
) -> dict[str, Any]:
    """Append one completed seed run atomically to CSV and JSONL logs."""
    grid = get_grid_settings()
    clean_metrics = {str(k): float(v) for k, v in metrics.items()}
    row: dict[str, Any] = {
        "run_key": make_run_key(cfg, seed),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "experiment_name": cfg.experiment_name,
        "stage": cfg.stage,
        "policy_name": cfg.policy_name,
        "data_label": cfg.data_label,
        "embedding_source": cfg.embedding_source,
        "encoder_mode": cfg.encoder_mode,
        "policy_arch": cfg.policy_arch,
        "coupling": cfg.coupling,
        "seed": int(seed),
        "episode_return": float(episode_return),
        "episode_steps": int(episode_steps),
        "H": grid["H"],
        "W": grid["W"],
        "T": grid["T"],
        "C": grid["C"],
        "D": grid["D"],
        "metrics_json": json.dumps(clean_metrics, sort_keys=True),
    }

    csv_file = Path(csv_path)
    csv_file.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_file.exists() or csv_file.stat().st_size == 0
    with csv_file.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RUN_CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    jsonl_file = Path(jsonl_path)
    jsonl_file.parent.mkdir(parents=True, exist_ok=True)
    rich_record = {**row, "metrics": clean_metrics, "config": cfg.to_dict()}
    with jsonl_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rich_record, sort_keys=True) + "\n")

    return row


def load_results_csv(csv_path: str | Path) -> list[dict[str, str]]:
    """Load run rows from CSV; returns an empty list if the file does not exist."""
    path = Path(csv_path)
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def aggregate_runs(
    rows: list[dict[str, str]],
    group_keys: tuple[str, ...] = DEFAULT_GROUP_KEYS,
) -> list[dict[str, Any]]:
    """Compute mean and std (ddof=0) of return and metrics across seeds per variant."""
    buckets: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in group_keys)
        buckets[key].append(row)

    summaries: list[dict[str, Any]] = []
    for key, items in buckets.items():
        returns = np.array([float(r["episode_return"]) for r in items], dtype=np.float64)
        metric_lists: dict[str, list[float]] = defaultdict(list)
        for r in items:
            m_dict = json.loads(r.get("metrics_json") or "{}")
            for mk, mv in m_dict.items():
                metric_lists[mk].append(float(mv))

        metric_stats = {
            mk: {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=0)),
            }
            for mk, vals in sorted(metric_lists.items())
        }
        entry = {k: v for k, v in zip(group_keys, key)}
        entry.update(
            {
                "n_seeds": len(items),
                "return_mean": float(np.mean(returns)),
                "return_std": float(np.std(returns, ddof=0)),
                "metrics_summary_json": json.dumps(metric_stats, sort_keys=True),
            }
        )
        summaries.append(entry)
    return summaries


def save_summaries(
    summaries: list[dict[str, Any]],
    csv_path: str | Path,
    json_path: str | Path,
) -> None:
    """Save aggregated summary table to both CSV and JSON."""
    csv_file = Path(csv_path)
    csv_file.parent.mkdir(parents=True, exist_ok=True)
    with csv_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_CSV_FIELDS)
        writer.writeheader()
        for item in summaries:
            writer.writerow({k: item.get(k, "") for k in SUMMARY_CSV_FIELDS})

    json_file = Path(json_path)
    json_file.parent.mkdir(parents=True, exist_ok=True)
    expanded = []
    for item in summaries:
        copy_item = dict(item)
        copy_item["metrics_summary"] = json.loads(copy_item.pop("metrics_summary_json", "{}"))
        expanded.append(copy_item)
    json_file.write_text(json.dumps(expanded, indent=2), encoding="utf-8")


def format_markdown_table(summaries: list[dict[str, Any]]) -> str:
    """Format aggregated summaries as a Markdown table using ASCII +/-."""
    header = "| Stage | Policy | Label | Enc | Policy Arch | Seeds | Return (mean +/- std) |"
    sep = "| :--- | :--- | :--- | :--- | :--- | :---: | :---: |"
    lines = [header, sep]
    for s in summaries:
        lines.append(
            f"| {s['stage']} | {s['policy_name']} | {s['data_label']} | "
            f"{s['embedding_source']}/{s['encoder_mode']} | {s['policy_arch']} | "
            f"{s['n_seeds']} | {s['return_mean']:+.4f} +/- {s['return_std']:.4f} |"
        )
    return "\n".join(lines)
