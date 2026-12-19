"""Kaggle-safe resumable PPO trainer for stage 3 pricing and stage 4 Maintenance"""

from __future__ import annotations

import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from agents.maintenance_env import MaintenanceEnv
from agents.masked_ppo import (
    MaskedActorCritic,
    PPOConfig,
    compute_gae,
    load_checkpoint,
    resolve_device,
    restore_rng_states,
    save_checkpoint,
)
from agents.pricing_env import PricingEnv
from agents.stage34_sim import Stage34Config
from experiments.config import VALID_DATA_LABELS
from experiments.logger import seed_everything

CURVE_FIELDS = ("variant", "seed", "env_step", "eval_return", "eval_std", "data_label")


def build_stage_env(stage: str, data_label: str = "synthetic"):
    cfg = Stage34Config(data_label=data_label)
    if stage == "pricing":
        return PricingEnv(config=cfg)
    if stage == "maintenance":
        return MaintenanceEnv(config=cfg)
    raise ValueError(f"Unknown stage={stage!r}. Expected 'pricing' or 'maintenance'.")


def _episode_seed(base_seed: int, episode_idx: int) -> int:
    return int(base_seed) * 10000 + int(episode_idx)


def _format_env_action(action_t: torch.Tensor, is_multidiscrete: bool):
    if is_multidiscrete:
        return action_t.squeeze(0).cpu().numpy().astype(np.int64)
    return int(action_t.item())


def evaluate_policy(
    model: MaskedActorCritic,
    stage: str,
    eval_seeds: tuple[int, ...],
    device: torch.device,
    data_label: str = "synthetic",
) -> tuple[float, float, dict[str, float]]:
    """Run deterministic masked evaluation over fixed seeds."""
    was_training = model.training
    model.eval()
    env = build_stage_env(stage, data_label=data_label)
    returns: list[float] = []
    term_accum: dict[str, list[float]] = defaultdict(list)

    with torch.no_grad():
        for s in eval_seeds:
            obs, _ = env.reset(seed=s)
            total_r, done = 0.0, False
            while not done:
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                mask_t = torch.as_tensor(env.action_masks(), dtype=torch.bool, device=device).unsqueeze(0)
                act_t, _, _, _ = model.get_action_and_value(obs_t, mask_t, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(
                    _format_env_action(act_t, model.is_multidiscrete)
                )
                total_r += float(reward)
                for k, v in info.get("reward_terms", {}).items():
                    term_accum[k].append(float(v))
                done = bool(terminated or truncated)
            returns.append(total_r)

    if was_training:
        model.train()
    metrics = {f"{k}_mean": float(np.mean(vs)) for k, vs in term_accum.items()}
    return float(np.mean(returns)), float(np.std(returns, ddof=0)), metrics


def _append_curve_row(
    csv_path: Path, variant: str, seed: int, env_step: int, eval_ret: float, eval_std: float, label: str
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CURVE_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                "variant": variant,
                "seed": int(seed),
                "env_step": int(env_step),
                "eval_return": float(eval_ret),
                "eval_std": float(eval_std),
                "data_label": label,
            }
        )


def _ppo_update(
    model: MaskedActorCritic,
    optimizer: torch.optim.Optimizer,
    ppo_cfg: PPOConfig,
    obs_b: torch.Tensor,
    mask_b: torch.Tensor,
    act_b: torch.Tensor,
    old_lp_b: torch.Tensor,
    adv_b: torch.Tensor,
    ret_b: torch.Tensor,
) -> tuple[float, float, float]:
    n_samples = int(obs_b.shape[0])
    if n_samples > 1:
        adv_b = (adv_b - adv_b.mean()) / (adv_b.std(unbiased=False) + 1.0e-8)

    mb_size = min(ppo_cfg.minibatch_size, n_samples)
    pg_losses, v_losses, ent_vals = [], [], []

    for _ in range(ppo_cfg.update_epochs):
        perm = torch.randperm(n_samples, device=obs_b.device)
        for start in range(0, n_samples, mb_size):
            idx = perm[start : start + mb_size]
            _, new_lp, entropy, new_val = model.get_action_and_value(
                obs_b[idx], mask_b[idx], action=act_b[idx]
            )
            ratio = torch.exp(new_lp - old_lp_b[idx])
            pg1 = -adv_b[idx] * ratio
            pg2 = -adv_b[idx] * torch.clamp(ratio, 1.0 - ppo_cfg.clip_coef, 1.0 + ppo_cfg.clip_coef)
            pg_loss = torch.max(pg1, pg2).mean()
            v_loss = 0.5 * ((new_val - ret_b[idx]) ** 2).mean()
            ent_loss = entropy.mean()
            loss = pg_loss + ppo_cfg.vf_coef * v_loss - ppo_cfg.ent_coef * ent_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), ppo_cfg.max_grad_norm)
            optimizer.step()

            pg_losses.append(float(pg_loss.item()))
            v_losses.append(float(v_loss.item()))
            ent_vals.append(float(ent_loss.item()))

    return float(np.mean(pg_losses)), float(np.mean(v_losses)), float(np.mean(ent_vals))


def train_ppo(
    stage: str,
    ppo_cfg: PPOConfig,
    seed: int = 0,
    data_label: str = "synthetic",
    checkpoint_dir: str | Path = "outputs/checkpoints",
    curve_csv: str | Path | None = None,
    resume: bool = False,
    device_str: str = "auto",
    embedding_source: str = "none",
) -> dict[str, Any]:
    """Train Masked PPO with periodic evaluation, curve logging, and resume."""
    if data_label not in VALID_DATA_LABELS:
        raise ValueError(f"data_label must be one of {VALID_DATA_LABELS}, got {data_label!r}")

    device = resolve_device(device_str)
    seed_everything(seed)
    env = build_stage_env(stage, data_label=data_label)
    model = MaskedActorCritic(env.observation_space, env.action_space, ppo_cfg.hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=ppo_cfg.lr, eps=1.0e-5)

    ckpt_root = Path(checkpoint_dir) / f"{stage}_seed{seed}"
    latest_ckpt = ckpt_root / "latest.pt"
    best_ckpt = ckpt_root / "best.pt"
    curve_path = Path(curve_csv) if curve_csv else Path("outputs/experiments") / f"{stage}_curves.csv"
    variant = f"{stage}_ppo_mlp"
    eval_seeds = tuple(100 + i for i in range(ppo_cfg.eval_episodes))
    metadata = {
        "stage": stage,
        "seed": int(seed),
        "data_label": data_label,
        "embedding_source": embedding_source,
        "policy_arch": "mlp",
    }

    global_step, update_idx, episode_idx = 0, 0, 0
    best_eval_return = -float("inf")

    if resume and latest_ckpt.exists():
        ckpt = load_checkpoint(latest_ckpt)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        global_step = int(ckpt["global_step"])
        update_idx = int(ckpt["update_idx"])
        episode_idx = int(ckpt["episode_idx"])
        best_eval_return = float(ckpt["best_eval_return"])
        restore_rng_states(ckpt)
        print(f"[RESUME] {stage} seed={seed} from step={global_step}, update={update_idx}, device={device}")
    else:
        if curve_path.exists() and not resume:
            curve_path.unlink()
        ev_mean, ev_std, _ = evaluate_policy(model, stage, eval_seeds, device, data_label)
        best_eval_return = ev_mean
        _append_curve_row(curve_path, variant, seed, 0, ev_mean, ev_std, data_label)
        save_checkpoint(best_ckpt, model, optimizer, 0, 0, 0, best_eval_return, ppo_cfg, metadata)
        print(f"[INIT] {stage} seed={seed} | step=0 | eval={ev_mean:+.4f} +/- {ev_std:.4f} | device={device}")

    obs_dim = int(env.observation_space.shape[0])
    r_steps = int(ppo_cfg.rollout_steps)
    act_shape = (r_steps, len(model.nvec)) if model.is_multidiscrete else (r_steps,)

    obs, _ = env.reset(seed=_episode_seed(seed, episode_idx))
    mask = env.action_masks()
    t_start = time.time()

    while global_step < ppo_cfg.total_timesteps:
        frac = max(0.1, 1.0 - float(global_step) / float(max(1, ppo_cfg.total_timesteps)))
        for pg in optimizer.param_groups:
            pg["lr"] = ppo_cfg.lr * frac

        obs_buf = np.zeros((r_steps, obs_dim), dtype=np.float32)
        mask_buf = np.zeros((r_steps, model.mask_dim), dtype=bool)
        act_buf = np.zeros(act_shape, dtype=np.int64)
        lp_buf = np.zeros(r_steps, dtype=np.float32)
        rew_buf = np.zeros(r_steps, dtype=np.float32)
        done_buf = np.zeros(r_steps, dtype=np.float32)
        val_buf = np.zeros(r_steps, dtype=np.float32)

        for t in range(r_steps):
            obs_buf[t] = obs
            mask_buf[t] = mask
            with torch.no_grad():
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                mask_t = torch.as_tensor(mask, dtype=torch.bool, device=device).unsqueeze(0)
                act_t, lp_t, _, val_t = model.get_action_and_value(obs_t, mask_t)
            act_buf[t] = act_t.squeeze(0).cpu().numpy().astype(np.int64)
            lp_buf[t] = float(lp_t.item())
            val_buf[t] = float(val_t.item())

            obs, reward, terminated, truncated, _ = env.step(
                _format_env_action(act_t, model.is_multidiscrete)
            )
            mask = env.action_masks()
            rew_buf[t] = float(reward)
            done = bool(terminated or truncated)
            done_buf[t] = float(done)
            global_step += 1
            if done:
                episode_idx += 1
                obs, _ = env.reset(seed=_episode_seed(seed, episode_idx))
                mask = env.action_masks()

        with torch.no_grad():
            next_val = float(
                model.get_value(torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)).item()
            )
        adv_np, ret_np = compute_gae(rew_buf, val_buf, done_buf, next_val, ppo_cfg.gamma, ppo_cfg.gae_lambda)
        pg_l, v_l, ent = _ppo_update(
            model,
            optimizer,
            ppo_cfg,
            torch.as_tensor(obs_buf, dtype=torch.float32, device=device),
            torch.as_tensor(mask_buf, dtype=torch.bool, device=device),
            torch.as_tensor(act_buf, dtype=torch.int64, device=device),
            torch.as_tensor(lp_buf, dtype=torch.float32, device=device),
            torch.as_tensor(adv_np, dtype=torch.float32, device=device),
            torch.as_tensor(ret_np, dtype=torch.float32, device=device),
        )
        update_idx += 1

        if update_idx % ppo_cfg.eval_every_updates == 0 or global_step >= ppo_cfg.total_timesteps:
            ev_mean, ev_std, _ = evaluate_policy(model, stage, eval_seeds, device, data_label)
            _append_curve_row(curve_path, variant, seed, global_step, ev_mean, ev_std, data_label)
            if ev_mean >= best_eval_return:
                best_eval_return = ev_mean
                save_checkpoint(
                    best_ckpt, model, optimizer, global_step, update_idx, episode_idx, best_eval_return, ppo_cfg, metadata
                )
            print(
                f"[UPD {update_idx:03d}] step={global_step:6d} | eval={ev_mean:+.4f} +/- {ev_std:.4f} "
                f"| pg={pg_l:+.4f} vf={v_l:.4f} ent={ent:.3f} | t={time.time() - t_start:.1f}s"
            )

        if update_idx % ppo_cfg.checkpoint_every_updates == 0 or global_step >= ppo_cfg.total_timesteps:
            save_checkpoint(
                latest_ckpt, model, optimizer, global_step, update_idx, episode_idx, best_eval_return, ppo_cfg, metadata
            )

    return {
        "stage": stage,
        "seed": int(seed),
        "global_step": int(global_step),
        "best_eval_return": float(best_eval_return),
        "latest_ckpt": str(latest_ckpt),
        "best_ckpt": str(best_ckpt),
        "curve_csv": str(curve_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Masked PPO for Pricing or Maintenance.")
    parser.add_argument("--stage", choices=("pricing", "maintenance"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-steps", type=int, default=8192)
    parser.add_argument("--rollout-steps", type=int, default=512)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--data-label", choices=VALID_DATA_LABELS, default="synthetic")
    parser.add_argument("--checkpoint-dir", default="outputs/checkpoints")
    parser.add_argument("--curve-csv", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = PPOConfig(
        total_timesteps=args.total_steps,
        rollout_steps=args.rollout_steps,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
    )
    out = train_ppo(
        stage=args.stage,
        ppo_cfg=cfg,
        seed=args.seed,
        data_label=args.data_label,
        checkpoint_dir=args.checkpoint_dir,
        curve_csv=args.curve_csv,
        resume=args.resume,
        device_str=args.device,
    )
    print(f"[DONE] Best eval={out['best_eval_return']:+.4f} | ckpt={out['best_ckpt']}")


if __name__ == "__main__":
    main()
