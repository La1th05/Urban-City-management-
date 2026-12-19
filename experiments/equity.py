"""District-level accessibility, Gini, and cost-burden equity analysis."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from agents.maintenance_baselines import (
    DoNothingMaintenancePolicy,
    FixedScheduleMaintenancePolicy,
    WorstFirstMaintenancePolicy,
)
from agents.maintenance_env import MaintenanceEnv
from agents.pricing_baselines import FixedPricePolicy, GridSearchPricingPolicy
from agents.pricing_env import PricingEnv
from agents.stage34_sim import Stage34Config, StandInSimulator
from experiments.config import VALID_DATA_LABELS, get_grid_settings
from experiments.logger import seed_everything

DISTRICT_NAMES = ("NW", "NE", "SW", "SE")
DEFAULT_INCOME_PROXY = np.array([1.2, 1.0, 0.85, 0.75], dtype=np.float32)

EQUITY_SUMMARY_FIELDS = (
    "stage",
    "policy_name",
    "data_label",
    "n_seeds",
    "acc_gini_mean",
    "acc_gini_std",
    "acc_gap_norm_mean",
    "acc_gap_norm_std",
    "burden_gap_mean",
    "burden_gap_std",
    "affordability_gap_mean",
    "affordability_gap_std",
    "mean_condition_mean",
)

EQUITY_DISTRICT_FIELDS = (
    "stage",
    "policy_name",
    "data_label",
    "district_id",
    "district_name",
    "acc_mean",
    "acc_std",
    "burden_ratio_mean",
    "affordability_mean",
    "edge_count_mean",
    "edge_cond_mean",
)


def make_quadrant_districts(h: int, w: int) -> np.ndarray:
    """Return [H, W] int64 district ids (0=NW, 1=NE, 2=SW, 3=SE)."""
    dmap = np.zeros((h, w), dtype=np.int64)
    mid_h, mid_w = h // 2, w // 2
    dmap[:mid_h, mid_w:] = 1
    dmap[mid_h:, :mid_w] = 2
    dmap[mid_h:, mid_w:] = 3
    return dmap


def compute_gini(values: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Compute weighted Gini coefficient via trapezoidal Lorenz curve in [0, 1]."""
    vals = np.maximum(0.0, np.asarray(values, dtype=np.float64).ravel())
    if vals.size == 0:
        return 0.0
    w = (
        np.ones_like(vals, dtype=np.float64)
        if weights is None
        else np.maximum(0.0, np.asarray(weights, dtype=np.float64).ravel())
    )
    w_sum = float(w.sum())
    if w_sum <= 1.0e-12:
        return 0.0
    weighted_vals = w * vals
    total_wv = float(weighted_vals.sum())
    if total_wv <= 1.0e-12:
        return 0.0

    order = np.argsort(vals, kind="mergesort")
    w_sorted = w[order] / w_sum
    wv_sorted = weighted_vals[order] / total_wv
    cum_pop = np.concatenate(([0.0], np.cumsum(w_sorted)))
    cum_val = np.concatenate(([0.0], np.cumsum(wv_sorted)))
    area = float(np.sum(np.diff(cum_pop) * 0.5 * (cum_val[:-1] + cum_val[1:])))
    return float(np.clip(1.0 - 2.0 * area, 0.0, 1.0))


def compute_hansen_accessibility(state: Any, decay_beta: float = 0.15) -> np.ndarray:
    """Vectorized Hansen-style job accessibility [H, W] float32 (single-hop transit proxy)."""
    grid = get_grid_settings()
    h, w = grid["H"], grid["W"]
    n_cells = h * w

    rows, cols = np.divmod(np.arange(n_cells, dtype=np.float32), float(w))
    dist = np.abs(rows[:, None] - rows[None, :]) + np.abs(cols[:, None] - cols[None, :])
    time_mat = (2.0 + 1.5 * dist).astype(np.float32)
    np.fill_diagonal(time_mat, 1.0)

    if state.edge_index.shape[1] > 0:
        src = state.edge_index[0].astype(np.int64)
        dst = state.edge_index[1].astype(np.int64)
        cond = np.maximum(0.25, state.asset_condition.astype(np.float32))
        eff_time = (state.edge_time_min.astype(np.float32) / cond).astype(np.float32)
        np.minimum.at(time_mat, (src, dst), eff_time)
        np.minimum.at(time_mat, (dst, src), eff_time)

    water_flat = np.asarray(state.water, dtype=bool).ravel()
    jobs_flat = np.where(water_flat, 0.0, np.asarray(state.jobs, dtype=np.float32).ravel())
    impedance = np.exp(-float(decay_beta) * time_mat).astype(np.float32)
    acc_flat = np.where(water_flat, 0.0, impedance @ jobs_flat).astype(np.float32)
    return acc_flat.reshape(h, w)


def compute_district_equity(
    state: Any,
    sim: StandInSimulator | None = None,
    districts: np.ndarray | None = None,
    income_proxy: np.ndarray | None = None,
    data_label: str = "synthetic",
) -> dict[str, Any]:
    """Compute per-district accessibility, cost burden, edge health, and city equity gaps."""
    if data_label not in VALID_DATA_LABELS:
        raise ValueError(f"data_label must be one of {VALID_DATA_LABELS}, got {data_label!r}.")
    grid = get_grid_settings()
    h, w = grid["H"], grid["W"]
    dmap = make_quadrant_districts(h, w) if districts is None else np.asarray(districts, dtype=np.int64)
    incomes = DEFAULT_INCOME_PROXY if income_proxy is None else np.asarray(income_proxy, dtype=np.float32)
    n_districts = int(incomes.shape[0])

    simulator = sim or StandInSimulator()
    _, stats = simulator.evaluate_pricing(state, float(state.fare), float(state.congestion_charge))
    transit_share = float(stats["transit_share"])
    avg_trip_fee = transit_share * float(state.fare) + (1.0 - transit_share) * float(state.congestion_charge)

    water = np.asarray(state.water, dtype=bool)
    pop = np.asarray(state.population, dtype=np.float32)
    jobs = np.asarray(state.jobs, dtype=np.float32)
    acc = compute_hansen_accessibility(state)
    origin_demand = np.asarray(state.demand, dtype=np.float32).sum(axis=1).reshape(h, w)
    total_origin_demand = max(1.0, float(origin_demand.sum()))

    src_nodes = state.edge_index[0].astype(np.int64)
    src_r, src_c = np.divmod(src_nodes, w)
    edge_districts = dmap[src_r, src_c] if src_nodes.size > 0 else np.empty((0,), dtype=np.int64)

    land_mask = ~water
    acc_gini = compute_gini(acc[land_mask], weights=pop[land_mask])

    per_district: list[dict[str, Any]] = []
    acc_means, burdens, afford_burdens = [], [], []
    for d_id in range(n_districts):
        cell_mask = (dmap == d_id) & land_mask
        d_pop = float(pop[cell_mask].sum())
        d_jobs = float(jobs[cell_mask].sum())
        if d_pop > 1.0e-6:
            d_acc = float(np.sum(acc[cell_mask] * pop[cell_mask]) / d_pop)
        else:
            d_acc = float(np.mean(acc[cell_mask])) if np.any(cell_mask) else 0.0

        q_share = float(origin_demand[dmap == d_id].sum()) / total_origin_demand
        inc_denom = max(1.0e-6, float(incomes[d_id]) * 5.0)
        # Matches StandInSimulator.evaluate_pricing burden_gap formulation
        burden_ratio = float((q_share * avg_trip_fee) / inc_denom)
        afford_burden = float(avg_trip_fee / inc_denom)

        e_mask = edge_districts == d_id
        e_count = int(np.sum(e_mask))
        e_cond = float(np.mean(state.asset_condition[e_mask])) if e_count > 0 else float("nan")

        name = DISTRICT_NAMES[d_id] if d_id < len(DISTRICT_NAMES) else f"D{d_id}"
        per_district.append(
            {
                "district_id": d_id,
                "district_name": name,
                "population": d_pop,
                "jobs": d_jobs,
                "accessibility_mean": d_acc,
                "avg_trip_fee": float(avg_trip_fee),
                "burden_ratio": burden_ratio,
                "affordability_burden": afford_burden,
                "edge_count": e_count,
                "edge_condition_mean": e_cond,
            }
        )
        acc_means.append(d_acc)
        burdens.append(burden_ratio)
        afford_burdens.append(afford_burden)

    mean_city_acc = max(1.0e-6, float(np.mean(acc_means)))
    acc_gap_norm = float((np.max(acc_means) - np.min(acc_means)) / mean_city_acc)
    burden_gap = float(np.clip(np.max(burdens) - np.min(burdens), 0.0, 1.0))
    afford_gap = float(np.max(afford_burdens) - np.min(afford_burdens))

    return {
        "data_label": data_label,
        "transit_share": transit_share,
        "accessibility_gini": acc_gini,
        "accessibility_gap_norm": acc_gap_norm,
        "burden_gap": burden_gap,
        "affordability_gap": afford_gap,
        "mean_asset_condition": float(np.mean(state.asset_condition)) if state.asset_condition.size else 0.0,
        "worst_district_id": int(np.argmin(acc_means)),
        "best_district_id": int(np.argmax(acc_means)),
        "per_district": per_district,
    }


def _write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def evaluate_baseline_equity(
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    output_dir: str | Path = "outputs/experiments/equity",
    data_label: str = "synthetic",
) -> tuple[Path, Path, Path]:
    """Evaluate terminal district equity across 5 seeds for Stages 3-4 baselines."""
    cfg = Stage34Config(data_label=data_label)
    specs = [
        ("pricing", "Pricing: Fixed", lambda: PricingEnv(config=cfg), lambda: FixedPricePolicy(2, 2)),
        ("pricing", "Pricing: GridSearch", lambda: PricingEnv(config=cfg), GridSearchPricingPolicy),
        ("maintenance", "Maint: DoNothing", lambda: MaintenanceEnv(config=cfg), DoNothingMaintenancePolicy),
        ("maintenance", "Maint: FixedSched", lambda: MaintenanceEnv(config=cfg), lambda: FixedScheduleMaintenancePolicy(2)),
        ("maintenance", "Maint: WorstFirst", lambda: MaintenanceEnv(config=cfg), WorstFirstMaintenancePolicy),
    ]

    summary_rows: list[dict[str, Any]] = []
    district_rows: list[dict[str, Any]] = []

    for stage, name, env_fn, pol_fn in specs:
        reports = []
        for s in seeds:
            seed_everything(s)
            env = env_fn()
            pol = pol_fn()
            env.reset(seed=s)
            done = False
            while not done:
                _, _, term, trunc, _ = env.step(pol.act(env))
                done = bool(term or trunc)
            reports.append(compute_district_equity(env.state, sim=env.sim, data_label=data_label))

        def _ms(key: str) -> tuple[float, float]:
            arr = np.array([float(r[key]) for r in reports], dtype=np.float64)
            return float(np.mean(arr)), float(np.std(arr, ddof=0))

        gini_m, gini_s = _ms("accessibility_gini")
        agap_m, agap_s = _ms("accessibility_gap_norm")
        bgap_m, bgap_s = _ms("burden_gap")
        fgap_m, fgap_s = _ms("affordability_gap")
        cond_m, _ = _ms("mean_asset_condition")

        summary_rows.append(
            {
                "stage": stage,
                "policy_name": name,
                "data_label": data_label,
                "n_seeds": len(seeds),
                "acc_gini_mean": round(gini_m, 6),
                "acc_gini_std": round(gini_s, 6),
                "acc_gap_norm_mean": round(agap_m, 6),
                "acc_gap_norm_std": round(agap_s, 6),
                "burden_gap_mean": round(bgap_m, 6),
                "burden_gap_std": round(bgap_s, 6),
                "affordability_gap_mean": round(fgap_m, 6),
                "affordability_gap_std": round(fgap_s, 6),
                "mean_condition_mean": round(cond_m, 6),
            }
        )

        for d_id in range(len(reports[0]["per_district"])):
            d_items = [r["per_district"][d_id] for r in reports]
            accs = np.array([x["accessibility_mean"] for x in d_items], dtype=np.float64)
            e_conds = np.array([x["edge_condition_mean"] for x in d_items], dtype=np.float64)
            finite_ec = e_conds[np.isfinite(e_conds)]
            district_rows.append(
                {
                    "stage": stage,
                    "policy_name": name,
                    "data_label": data_label,
                    "district_id": d_id,
                    "district_name": d_items[0]["district_name"],
                    "acc_mean": round(float(np.mean(accs)), 6),
                    "acc_std": round(float(np.std(accs, ddof=0)), 6),
                    "burden_ratio_mean": round(float(np.mean([x["burden_ratio"] for x in d_items])), 6),
                    "affordability_mean": round(float(np.mean([x["affordability_burden"] for x in d_items])), 6),
                    "edge_count_mean": round(float(np.mean([x["edge_count"] for x in d_items])), 3),
                    "edge_cond_mean": round(float(np.mean(finite_ec)), 6) if finite_ec.size else "",
                }
            )

    out_dir = Path(output_dir)
    sum_csv = out_dir / "equity_summary.csv"
    dist_csv = out_dir / "equity_districts.csv"
    fig_path = out_dir / "district_equity.png"
    _write_csv(sum_csv, EQUITY_SUMMARY_FIELDS, summary_rows)
    _write_csv(dist_csv, EQUITY_DISTRICT_FIELDS, district_rows)
    plot_equity_summary(sum_csv, dist_csv, fig_path)
    return sum_csv, dist_csv, fig_path


def plot_equity_summary(sum_csv: Path, dist_csv: Path, out_path: Path) -> Path:
    """Plot city equity gaps and per-district accessibility strictly from logged CSVs."""
    with sum_csv.open("r", newline="", encoding="utf-8") as f:
        sum_rows = list(csv.DictReader(f))
    with dist_csv.open("r", newline="", encoding="utf-8") as f:
        dist_rows = list(csv.DictReader(f))
    if not sum_rows or not dist_rows:
        raise ValueError("Equity CSV inputs must be non-empty.")

    label_tag = ",".join(sorted({r["data_label"] for r in sum_rows}))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    names = [r["policy_name"] for r in sum_rows]
    ginis = [float(r["acc_gini_mean"]) for r in sum_rows]
    g_errs = [float(r["acc_gini_std"]) for r in sum_rows]
    bgaps = [float(r["burden_gap_mean"]) for r in sum_rows]
    b_errs = [float(r["burden_gap_std"]) for r in sum_rows]
    x = np.arange(len(names))
    w_bar = 0.36
    ax1.bar(x - w_bar / 2, ginis, w_bar, yerr=g_errs, capsize=4, label="Acc. Gini", color="#4c78a8")
    ax1.bar(x + w_bar / 2, bgaps, w_bar, yerr=b_errs, capsize=4, label="Burden Gap", color="#e45756")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax1.set_ylabel("Inequality Score (lower = fairer)")
    ax1.set_title(f"Citywide Equity Gaps [{label_tag}]")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="best", fontsize=8)

    focus_pol = "Pricing: GridSearch"
    d_sub = [r for r in dist_rows if r["policy_name"] == focus_pol] or dist_rows[:4]
    d_names = [r["district_name"] for r in d_sub]
    d_acc = [float(r["acc_mean"]) for r in d_sub]
    d_err = [float(r["acc_std"]) for r in d_sub]
    ax2.bar(d_names, d_acc, yerr=d_err, capsize=5, color=["#54a24b", "#72b7b2", "#f58518", "#e45756"])
    ax2.set_ylabel("Hansen Accessibility (pop-weighted)")
    ax2.set_title(f"District Access: {focus_pol} [{label_tag}]")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    fig.text(0.01, 0.01, f"Source logs: {sum_csv.name}, {dist_csv.name}", fontsize=7, color="#555555")
    plt.tight_layout(rect=(0.0, 0.03, 1.0, 1.0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute district equity metrics for Stage 3-4 baselines.")
    parser.add_argument("--output-dir", default="outputs/experiments/equity")
    parser.add_argument("--data-label", choices=VALID_DATA_LABELS, default="synthetic")
    args = parser.parse_args()

    sum_csv, dist_csv, fig_path = evaluate_baseline_equity(output_dir=args.output_dir, data_label=args.data_label)
    print(f"Saved equity logs: {sum_csv}, {dist_csv}")
    print(f"Saved equity figure: {fig_path} (do not commit outputs/).")


if __name__ == "__main__":
    main()
