"""Config-driven multi-seed runner with resume support for Kaggle/local runs."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np

from agents.maintenance_baselines import (
    DoNothingMaintenancePolicy,
    FixedScheduleMaintenancePolicy,
    WorstFirstMaintenancePolicy,
)
from agents.maintenance_env import MaintenanceEnv
from agents.pricing_baselines import FixedPricePolicy, GridSearchPricingPolicy
from agents.pricing_env import PricingEnv
from agents.stage34_sim import Stage34Config
from experiments.config import ExperimentConfig, make_run_key
from experiments.logger import (
    aggregate_runs,
    append_run_record,
    format_markdown_table,
    load_results_csv,
    save_summaries,
    seed_everything,
)
from experiments.plots import plot_bar_with_errorbars

RunnerFn = Callable[[ExperimentConfig, int], tuple[float, int, dict[str, float]]]

POLICY_REGISTRY: dict[str, RunnerFn] = {}


def register_runner(name: str, fn: RunnerFn) -> None:
    """Register any stage agent or baseline (used by Members 1-4 for ablations)."""
    POLICY_REGISTRY[name] = fn


def _rollout_stage_env(env, policy, seed: int) -> tuple[float, int, dict[str, float]]:
    seed_everything(seed)
    env.reset(seed=seed)
    total_reward = 0.0
    steps = 0
    term_accum: dict[str, list[float]] = defaultdict(list)
    last_info: dict[str, Any] = {}

    done = False
    while not done:
        action = policy.act(env)
        _, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        steps += 1
        for k, v in info.get("reward_terms", {}).items():
            term_accum[k].append(float(v))
        last_info = info
        done = bool(terminated or truncated)

    metrics = {f"{k}_mean": float(np.mean(vs)) for k, vs in term_accum.items()}
    if "budget" in last_info:
        metrics["final_budget"] = float(last_info["budget"])
    return total_reward, steps, metrics


def _register_stage34_baselines() -> None:
    sim_cfg = Stage34Config()
    entries: list[tuple[str, Callable[[], Any], Callable[[], Any]]] = [
        ("Pricing: Fixed", lambda: PricingEnv(config=sim_cfg), lambda: FixedPricePolicy(2, 2)),
        ("Pricing: GridSearch", lambda: PricingEnv(config=sim_cfg), GridSearchPricingPolicy),
        ("Maint: DoNothing", lambda: MaintenanceEnv(config=sim_cfg), DoNothingMaintenancePolicy),
        ("Maint: FixedSched", lambda: MaintenanceEnv(config=sim_cfg), lambda: FixedScheduleMaintenancePolicy(2)),
        ("Maint: WorstFirst", lambda: MaintenanceEnv(config=sim_cfg), WorstFirstMaintenancePolicy),
    ]
    for name, env_fn, pol_fn in entries:
        if name not in POLICY_REGISTRY:
            register_runner(
                name,
                lambda _cfg, seed, ef=env_fn, pf=pol_fn: _rollout_stage_env(ef(), pf(), seed),
            )


def run_suite(
    configs: list[ExperimentConfig],
    output_dir: str | Path = "outputs/experiments",
    resume: bool = True,
) -> tuple[list[dict[str, Any]], Path, Path]:
    """Execute configs over their seeds, log to CSV/JSONL, and write aggregated summaries."""
    _register_stage34_baselines()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs_csv = out / "runs.csv"
    runs_jsonl = out / "runs.jsonl"
    summary_csv = out / "summary.csv"
    summary_json = out / "summary.json"

    existing_rows = load_results_csv(runs_csv) if resume else []
    done_keys = {r["run_key"] for r in existing_rows}

    if not resume:
        for p in (runs_csv, runs_jsonl):
            if p.exists():
                p.unlink()

    for cfg in configs:
        if cfg.policy_name not in POLICY_REGISTRY:
            raise KeyError(
                f"Unknown policy_name={cfg.policy_name!r}. "
                f"Registered: {sorted(POLICY_REGISTRY.keys())}"
            )
        runner = POLICY_REGISTRY[cfg.policy_name]
        for seed in cfg.seeds:
            key = make_run_key(cfg, seed)
            if resume and key in done_keys:
                continue
            ep_return, ep_steps, metrics = runner(cfg, seed)
            append_run_record(cfg, seed, ep_return, ep_steps, metrics, runs_csv, runs_jsonl)
            done_keys.add(key)

    all_rows = load_results_csv(runs_csv)
    summaries = aggregate_runs(all_rows)
    save_summaries(summaries, summary_csv, summary_json)
    return summaries, runs_csv, summary_csv


def default_stage34_configs() -> list[ExperimentConfig]:
    """Default 5-seed baseline configs for Stage 3 Pricing and Stage 4 Maintenance."""
    seeds = (0, 1, 2, 3, 4)
    return [
        ExperimentConfig("stage3_baselines", "pricing", "Pricing: Fixed", "synthetic", seeds),
        ExperimentConfig("stage3_baselines", "pricing", "Pricing: GridSearch", "synthetic", seeds),
        ExperimentConfig("stage4_baselines", "maintenance", "Maint: DoNothing", "synthetic", seeds),
        ExperimentConfig("stage4_baselines", "maintenance", "Maint: FixedSched", "synthetic", seeds),
        ExperimentConfig("stage4_baselines", "maintenance", "Maint: WorstFirst", "synthetic", seeds),
    ]


def main() -> None:
    out_dir = Path("outputs/experiments")
    configs = default_stage34_configs()
    summaries, runs_csv, summary_csv = run_suite(configs, output_dir=out_dir, resume=True)

    print("=== Experiment Harness Summary (ddof=0) ===")
    print(format_markdown_table(summaries))

    p_fig = plot_bar_with_errorbars(
        summary_csv,
        out_dir / "pricing_baselines_bar.png",
        title="Stage 3 Pricing Baselines",
        stage_filter="pricing",
    )
    m_fig = plot_bar_with_errorbars(
        summary_csv,
        out_dir / "maintenance_baselines_bar.png",
        title="Stage 4 Maintenance Baselines",
        stage_filter="maintenance",
    )
    print(f"Logs written: {runs_csv}, {summary_csv}")
    print(f"Figures saved from logs: {p_fig}, {m_fig} (do not commit outputs/).")


if __name__ == "__main__":
    main()
