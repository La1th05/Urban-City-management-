"""Evaluate saved PPO checkpoints against classical baselines via the Task 4 harness."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from agents.masked_ppo import load_policy_model, resolve_device
from agents.train_ppo import build_stage_env
from experiments.config import ExperimentConfig
from experiments.logger import format_markdown_table
from experiments.plots import plot_bar_with_errorbars, plot_learning_curves
from experiments.runner import register_runner, run_suite


def _make_ppo_runner(stage: str, ckpt_path: Path, device: torch.device):
    env_probe = build_stage_env(stage)
    model, _ = load_policy_model(ckpt_path, env_probe.observation_space, env_probe.action_space, device)

    def _run(cfg: ExperimentConfig, seed: int) -> tuple[float, int, dict[str, float]]:
        env = build_stage_env(stage, data_label=cfg.data_label)
        obs, _ = env.reset(seed=seed)
        total_reward, steps = 0.0, 0
        term_accum: dict[str, list[float]] = defaultdict(list)
        last_info = {}
        done = False

        with torch.no_grad():
            while not done:
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                mask_t = torch.as_tensor(env.action_masks(), dtype=torch.bool, device=device).unsqueeze(0)
                act_t, _, _, _ = model.get_action_and_value(obs_t, mask_t, deterministic=True)
                action = (
                    act_t.squeeze(0).cpu().numpy().astype(np.int64)
                    if model.is_multidiscrete
                    else int(act_t.item())
                )
                obs, reward, terminated, truncated, info = env.step(action)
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

    return _run


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark PPO checkpoints vs baselines.")
    parser.add_argument("--pricing-ckpt", default="outputs/checkpoints/pricing_seed0/best.pt")
    parser.add_argument("--maint-ckpt", default="outputs/checkpoints/maintenance_seed0/best.pt")
    parser.add_argument("--pricing-curves", default="outputs/experiments/pricing_curves.csv")
    parser.add_argument("--maint-curves", default="outputs/experiments/maintenance_curves.csv")
    parser.add_argument("--output-dir", default="outputs/experiments/ppo_comparison")
    parser.add_argument("--data-label", default="synthetic")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    seeds = (0, 1, 2, 3, 4)
    configs = [
        ExperimentConfig("stage3_compare", "pricing", "Pricing: Fixed", args.data_label, seeds),
        ExperimentConfig("stage3_compare", "pricing", "Pricing: GridSearch", args.data_label, seeds),
        ExperimentConfig("stage4_compare", "maintenance", "Maint: DoNothing", args.data_label, seeds),
        ExperimentConfig("stage4_compare", "maintenance", "Maint: FixedSched", args.data_label, seeds),
        ExperimentConfig("stage4_compare", "maintenance", "Maint: WorstFirst", args.data_label, seeds),
    ]

    p_ckpt = Path(args.pricing_ckpt)
    if p_ckpt.exists():
        register_runner("Pricing: PPO", _make_ppo_runner("pricing", p_ckpt, device))
        configs.append(
            ExperimentConfig("stage3_compare", "pricing", "Pricing: PPO", args.data_label, seeds, policy_arch="mlp")
        )
    else:
        print(f"[INFO] Skipping Pricing: PPO (checkpoint not found: {p_ckpt})")

    m_ckpt = Path(args.maint_ckpt)
    if m_ckpt.exists():
        register_runner("Maint: PPO", _make_ppo_runner("maintenance", m_ckpt, device))
        configs.append(
            ExperimentConfig("stage4_compare", "maintenance", "Maint: PPO", args.data_label, seeds, policy_arch="mlp")
        )
    else:
        print(f"[INFO] Skipping Maint: PPO (checkpoint not found: {m_ckpt})")

    out_dir = Path(args.output_dir)
    summaries, _, summary_csv = run_suite(configs, output_dir=out_dir, resume=False)
    print(f"=== PPO vs Baselines [{args.data_label}] ===")
    print(format_markdown_table(summaries))

    plot_bar_with_errorbars(summary_csv, out_dir / "pricing_ppo_vs_baselines.png", "Pricing: PPO vs Baselines", "pricing")
    plot_bar_with_errorbars(summary_csv, out_dir / "maint_ppo_vs_baselines.png", "Maintenance: PPO vs Baselines", "maintenance")

    if Path(args.pricing_curves).exists():
        plot_learning_curves(args.pricing_curves, out_dir / "pricing_learning_curve.png", "Stage 3 Pricing PPO Learning Curve")
    if Path(args.maint_curves).exists():
        plot_learning_curves(args.maint_curves, out_dir / "maint_learning_curve.png", "Stage 4 Maintenance PPO Learning Curve")
    print(f"Saved logs and figures under {out_dir} (do not commit outputs/).")


if __name__ == "__main__":
    main()
