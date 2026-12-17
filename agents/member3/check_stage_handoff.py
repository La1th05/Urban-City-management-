"""Exercise the team's stage 3 and 4 environments on six synthetic stage 2 outputs.

Run from the integrated repository: python -m agents.member3.check_stage_handoff
This is a deterministic interface check, not a trained pricing or repair policy.
"""
import argparse
from pathlib import Path

import numpy as np

from agents.maintenance_env import MaintenanceEnv
from agents.pricing_env import PricingEnv
from agents.stage34_sim import Stage34Config, StandInCityState
from common import get_settings

from .city import City, CityState, Config


def load_state(path):
    with np.load(path, allow_pickle=False) as archive:
        values = {key: archive[key] for key in archive.files}
    for k in ("budget", "fare", "congestion_charge"):
        values[k] = float(values[k].item())
    s = CityState(**values).stage34()
    assert isinstance(s, StandInCityState)
    s.validate()
    cfg = get_settings()
    n = cfg.H * cfg.W
    assert 0 <= s.budget <= 1 and 0 <= s.fare
    assert 0 <= s.land_use.min() and s.land_use.max() < len(cfg.LAND_USE)
    assert s.edge_index.shape[1] > 0
    assert s.edge_index.min() >= 0 and s.edge_index.max() < n
    for key, arr in values.items():
        assert np.isfinite(arr).all(), (path.name, key)
        assert np.array_equal(getattr(s, key), arr), key
    return s


def episode(env, start, seed, limit, is_pricing):
    obs, _ = env.reset(seed=seed)
    assert env.observation_space.contains(obs) and np.isfinite(obs).all()
    # No fallback to an unrelated dummy city is allowed.
    for key in ("edge_index", "land_use", "population", "water", "demand", "asset_condition"):
        np.testing.assert_array_equal(getattr(env.state, key), getattr(start, key))
    if not is_pricing:
        assert np.isclose(env.state.budget, start.budget)
        assert env.action_space.n == start.edge_index.shape[1] + 1
    for step in range(1, limit + 1):
        mask = env.action_masks()
        if is_pricing:
            # Use the second fare and charge levels if allowed.
            groups = np.split(mask, np.cumsum(env.action_space.nvec)[:-1])
            action = np.array([1 if len(g) > 1 and g[1] else np.flatnonzero(g)[0]
                               for g in groups], dtype=np.int64)
        else:
            candidates = np.flatnonzero(mask[1:])
            if len(candidates):
                worst = np.argmin(env.state.asset_condition[candidates])
                action = int(candidates[worst]) + 1
            else:
                action = 0
            assert mask[action]
        assert env.action_space.contains(action)
        obs, reward, ended, truncated, info = env.step(action)
        assert env.observation_space.contains(obs) and np.isfinite(obs).all()
        assert isinstance(reward, float) and np.isfinite(reward)
        assert info["reward_terms"] and all(np.isfinite(v) for v in info["reward_terms"].values())
        assert env.state.budget >= -1e-7 and np.isfinite(env.state.budget)
        if ended or truncated:
            env.state.validate()
            return env.state.copy(), step
    raise AssertionError("Episode exceeded configured horizon")


def check(root):
    if not __debug__:
        raise RuntimeError("Run without -O for validation.")
    data = root / "data"
    if (data / "city_seed0.npz").is_file() and any(
        (data / name).is_file() for name in ("embeddings_city0.npy", "embeddings.npy")
    ):
        c = City(Config(embedding_source="real", data_dir=str(data)))
        print("PASS: local encoder file loaded", c.emb.shape, "(provenance not verified)")
    else:
        print("SKIP: city 0 encoder export or metadata absent. No MAE training.")
    for policy in ("mlp", "gnn"):
        for seed in range(3):
            path = root / "outputs" / "member3" / f"handoff_{policy}_{seed}.npz"
            if not path.is_file():
                raise SystemExit(f"Missing {path.name}. Run the Member 3 pipeline first.")
            state = load_state(path)
            # The default of 32 would silently hide most of the grid edges.
            edges = state.edge_index.shape[1]
            cfg = Stage34Config(max_edges=edges)
            pricing = PricingEnv(initial_state=state, config=cfg)
            priced, p = episode(pricing, state, seed, cfg.pricing_steps, True)
            maint = MaintenanceEnv(initial_state=priced, config=cfg)
            repaired, m = episode(maint, priced, seed, cfg.maintenance_steps, False)
            assert repaired.budget <= priced.budget + 1e-6
            print(f"PASS: {path.name} | edges {edges} | pricing steps {p} | maintenance steps {m}")
    print("PASS: 6 synthetic handoffs into pricing and maintenance (interface tests only).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    check(parser.parse_args().root)
