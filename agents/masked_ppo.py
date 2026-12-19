"""Pure-PyTorch Masked PPO actor-critic, GAE, and atomic checkpoint helpers."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

MASKED_LOGIT = -1.0e8


@dataclass(frozen=True)
class PPOConfig:
    """Hyperparameters and checkpoint settings for Masked PPO."""

    total_timesteps: int = 8192
    rollout_steps: int = 512
    minibatch_size: int = 128
    update_epochs: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    lr: float = 3.0e-4
    hidden_dim: int = 64
    eval_every_updates: int = 2
    eval_episodes: int = 5
    checkpoint_every_updates: int = 2


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve 'auto' to CUDA when available, otherwise CPU."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _init_linear(layer: nn.Linear, std: float = float(np.sqrt(2.0))) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class MaskedActorCritic(nn.Module):
    """Shared MLP actor-critic supporting Discrete and MultiDiscrete action masks."""

    def __init__(
        self,
        obs_space: gym.Space,
        action_space: gym.Space,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        if not isinstance(obs_space, gym.spaces.Box) or len(obs_space.shape) != 1:
            raise TypeError(f"Expected 1D Box obs space, got {obs_space!r}")

        obs_dim = int(obs_space.shape[0])
        self.hidden_dim = int(hidden_dim)
        self.trunk = nn.Sequential(
            _init_linear(nn.Linear(obs_dim, self.hidden_dim)),
            nn.Tanh(),
            _init_linear(nn.Linear(self.hidden_dim, self.hidden_dim)),
            nn.Tanh(),
        )
        self.critic = _init_linear(nn.Linear(self.hidden_dim, 1), std=1.0)

        if isinstance(action_space, gym.spaces.MultiDiscrete):
            self.is_multidiscrete = True
            self.nvec = tuple(int(n) for n in action_space.nvec)
            self.mask_dim = sum(self.nvec)
            self.actor = _init_linear(nn.Linear(self.hidden_dim, self.mask_dim), std=0.01)
        elif isinstance(action_space, gym.spaces.Discrete):
            self.is_multidiscrete = False
            self.nvec = (int(action_space.n),)
            self.mask_dim = int(action_space.n)
            self.actor = _init_linear(nn.Linear(self.hidden_dim, self.mask_dim), std=0.01)
        else:
            raise TypeError(f"Unsupported action space: {type(action_space)}")

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(self.trunk(obs)).squeeze(-1)

    def _build_dists(self, logits: torch.Tensor, mask: torch.Tensor) -> list[Categorical]:
        mask_bool = mask.bool()
        if self.is_multidiscrete:
            logit_parts = torch.split(logits, self.nvec, dim=-1)
            mask_parts = torch.split(mask_bool, self.nvec, dim=-1)
        else:
            logit_parts = (logits,)
            mask_parts = (mask_bool,)

        dists: list[Categorical] = []
        for lp, mp in zip(logit_parts, mask_parts):
            if not bool(mp.any(dim=-1).all()):
                raise ValueError("Action mask contains a row with zero valid actions.")
            masked = lp.masked_fill(~mp, MASKED_LOGIT)
            dists.append(Categorical(logits=masked))
        return dists

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        mask: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.trunk(obs)
        logits = self.actor(hidden)
        value = self.critic(hidden).squeeze(-1)
        dists = self._build_dists(logits, mask)

        if self.is_multidiscrete:
            chosen_parts: list[torch.Tensor] = []
            log_probs: list[torch.Tensor] = []
            entropies: list[torch.Tensor] = []
            for idx, dist in enumerate(dists):
                if action is None:
                    act_i = torch.argmax(dist.logits, dim=-1) if deterministic else dist.sample()
                else:
                    act_i = action[:, idx].long()
                chosen_parts.append(act_i.long())
                log_probs.append(dist.log_prob(act_i))
                entropies.append(dist.entropy())
            out_action = torch.stack(chosen_parts, dim=-1)
            return out_action, sum(log_probs), sum(entropies), value

        dist = dists[0]
        if action is None:
            out_action = (torch.argmax(dist.logits, dim=-1) if deterministic else dist.sample()).long()
        else:
            out_action = action.long()
        return out_action, dist.log_prob(out_action), dist.entropy(), value


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    next_value: float,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Generalized Advantage Estimation and returns in float32."""
    n_steps = len(rewards)
    advantages = np.zeros(n_steps, dtype=np.float32)
    last_gae = 0.0

    for t in reversed(range(n_steps)):
        next_non_terminal = 1.0 - float(dones[t])
        next_val = float(next_value) if t == n_steps - 1 else float(values[t + 1])
        delta = float(rewards[t]) + gamma * next_val * next_non_terminal - float(values[t])
        last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
        advantages[t] = float(last_gae)

    returns = (advantages + values).astype(np.float32)
    return advantages, returns


def save_checkpoint(
    path: str | Path,
    model: MaskedActorCritic,
    optimizer: torch.optim.Optimizer,
    global_step: int,
    update_idx: int,
    episode_idx: int,
    best_eval_return: float,
    ppo_cfg: PPOConfig,
    metadata: dict[str, Any],
) -> Path:
    """Atomically save model, optimizer, counters, metadata, and RNG states."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(".pt.tmp")

    payload: dict[str, Any] = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "global_step": int(global_step),
        "update_idx": int(update_idx),
        "episode_idx": int(episode_idx),
        "best_eval_return": float(best_eval_return),
        "hidden_dim": int(model.hidden_dim),
        "ppo_config": asdict(ppo_cfg),
        "metadata": dict(metadata),
        "rng_python": random.getstate(),
        "rng_numpy": np.random.get_state(),
        "rng_torch_cpu": torch.get_rng_state(),
        "rng_torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    torch.save(payload, tmp_path)
    tmp_path.replace(dest)
    return dest


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load a trusted local checkpoint onto CPU for safe cross-device resume."""
    return torch.load(Path(path), map_location="cpu", weights_only=False)


def restore_rng_states(ckpt: dict[str, Any]) -> None:
    """Restore Python, NumPy, and PyTorch RNG states saved inside a checkpoint."""
    if "rng_python" in ckpt:
        random.setstate(ckpt["rng_python"])
    if "rng_numpy" in ckpt:
        np.random.set_state(ckpt["rng_numpy"])
    if "rng_torch_cpu" in ckpt:
        torch.set_rng_state(ckpt["rng_torch_cpu"].cpu())
    cuda_states = ckpt.get("rng_torch_cuda")
    if cuda_states is not None and torch.cuda.is_available():
        cpu_cuda_states = [s.cpu() for s in cuda_states]
        if len(cpu_cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cpu_cuda_states)


def load_policy_model(
    ckpt_path: str | Path,
    obs_space: gym.Space,
    action_space: gym.Space,
    device: torch.device,
) -> tuple[MaskedActorCritic, dict[str, Any]]:
    """Rebuild MaskedActorCritic matching checkpoint hidden_dim and load weights."""
    ckpt = load_checkpoint(ckpt_path)
    hidden_dim = int(ckpt.get("hidden_dim", 64))
    model = MaskedActorCritic(obs_space, action_space, hidden_dim=hidden_dim).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, dict(ckpt.get("metadata", {}))
