"""Fast CPU acceptance tests for Masked PPO training, masking, checkpointing, and resume."""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path

import numpy as np
import torch

from agents.maintenance_env import MaintenanceEnv
from agents.masked_ppo import MaskedActorCritic, PPOConfig, load_policy_model
from agents.train_ppo import build_stage_env, evaluate_policy, train_ppo


def _check_stage_train_resume(stage: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ckpt_dir = Path(tmp) / "ckpts"
        curve_csv = Path(tmp) / f"{stage}_curves.csv"

        cfg1 = PPOConfig(
            total_timesteps=64,
            rollout_steps=32,
            minibatch_size=16,
            update_epochs=2,
            eval_every_updates=1,
            eval_episodes=2,
            checkpoint_every_updates=1,
        )
        res1 = train_ppo(
            stage=stage,
            ppo_cfg=cfg1,
            seed=7,
            checkpoint_dir=ckpt_dir,
            curve_csv=curve_csv,
            resume=False,
            device_str="cpu",
        )
        assert res1["global_step"] == 64
        assert Path(res1["latest_ckpt"]).exists()
        assert Path(res1["best_ckpt"]).exists()

        # Resume to 128 steps without overwriting prior progress
        cfg2 = PPOConfig(
            total_timesteps=128,
            rollout_steps=32,
            minibatch_size=16,
            update_epochs=2,
            eval_every_updates=1,
            eval_episodes=2,
            checkpoint_every_updates=1,
        )
        res2 = train_ppo(
            stage=stage,
            ppo_cfg=cfg2,
            seed=7,
            checkpoint_dir=ckpt_dir,
            curve_csv=curve_csv,
            resume=True,
            device_str="cpu",
        )
        assert res2["global_step"] == 128

        with curve_csv.open("r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        steps = [int(r["env_step"]) for r in rows]
        assert steps == [0, 32, 64, 96, 128], f"Unexpected curve steps: {steps}"
        assert all(np.isfinite(float(r["eval_return"])) for r in rows)

        # Deterministic reload check
        env = build_stage_env(stage)
        model, meta = load_policy_model(res2["best_ckpt"], env.observation_space, env.action_space, torch.device("cpu"))
        assert meta["stage"] == stage
        r_a, _, _ = evaluate_policy(model, stage, (100, 101), torch.device("cpu"))
        r_b, _, _ = evaluate_policy(model, stage, (100, 101), torch.device("cpu"))
        assert abs(r_a - r_b) < 1.0e-6


def _check_strict_maintenance_masking() -> None:
    env = MaintenanceEnv()
    obs, _ = env.reset(seed=3)
    assert env.state is not None
    # Force almost zero budget so only action 0 (do nothing) is affordable
    env.state.budget = 0.0001
    mask = env.action_masks()
    assert bool(mask[0]) and not bool(mask[1:].any())

    model = MaskedActorCritic(env.observation_space, env.action_space, hidden_dim=32)
    obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
    mask_t = torch.as_tensor(mask, dtype=torch.bool).unsqueeze(0)
    for _ in range(50):
        act_t, lp_t, ent_t, val_t = model.get_action_and_value(obs_t, mask_t)
        assert int(act_t.item()) == 0
        assert torch.isfinite(lp_t).all() and torch.isfinite(ent_t).all() and torch.isfinite(val_t).all()


def main() -> None:
    _check_strict_maintenance_masking()
    print("[PASS] Strict MaintenanceEnv action-masking test passed.")
    _check_stage_train_resume("pricing")
    print("[PASS] Pricing PPO train, checkpoint, resume, and eval replay passed.")
    _check_stage_train_resume("maintenance")
    print("[PASS] Maintenance PPO train, checkpoint, resume, and eval replay passed.")


if __name__ == "__main__":
    main()
