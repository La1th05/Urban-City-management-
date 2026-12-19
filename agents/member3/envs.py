import gymnasium as gym
import numpy as np
from gymnasium import spaces

from agents.zoning_env import ZoningEnv as BaseZoning


def valid(env, action):
    if env._done:
        raise RuntimeError("Call reset first")
    if not env.action_space.contains(action) or not env.action_masks()[int(action)]:
        raise ValueError("Invalid or masked action")


class ZoningEnv(BaseZoning):
    def __init__(self, city):
        super().__init__()
        self.city = city
        self._water = city.water
        self._active_cells = city.ids
        self._embeddings = city.emb

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        self._land_use = np.full(self._water.shape, -1, np.int64)
        self._position = 0
        self._done = False
        return self._observe(), {"data_label": self.city.cfg.data_label}

    def step(self, action):
        valid(self, action)
        i = self._cursor()
        a = int(action)
        near = self._land_use.ravel()[self.city.adj[i]]
        terms = {
            "suitability": float(self.city.suit[i, a] - 0.5),
            "industrial_buffer": float(
                -0.15 * np.sum(((near == 2) & (a == 0)) | ((near == 0) & (a == 2)))
            ),
            "green_access": float(
                0.06 * np.sum(((near == 3) & (a == 0)) | ((near == 0) & (a == 3)))
            ),
        }
        self._land_use.flat[i] = a
        self._position += 1
        self._done = self._position == len(self._active_cells)
        info = dict(
            reward_terms=terms, assigned_cell=divmod(i, self.w), data_label=self.city.cfg.data_label
        )
        return self._observe(), sum(terms.values()), self._done, False, info


class TransitEnv(gym.Env):
    def __init__(self, city, plan=None):
        self.city = city
        self.state = city.state(city.rule if plan is None else plan)
        self.paths = city.paths(self.state)
        k = city.cfg.k
        self.k = k
        self.cost = np.array([0.09 + 0.025 * (len(p) - 1) for p in self.paths], "f")
        self.catch = np.zeros((k, city.water.size), bool)
        for r, path in enumerate(self.paths):
            for i in path:
                self.catch[r, [i] + city.adj[i]] = True
        self.pop = self.state.population.ravel()
        self.flow = self.state.demand.sum(0) + self.state.demand.sum(1)
        self.action_space = spaces.Discrete(k + 1)
        self.observation_space = spaces.Dict(
            {
                "route_costs": spaces.Box(0, np.inf, (k,), np.float32),
                "built_routes": spaces.MultiBinary(k),
                "budget": spaces.Box(0, np.inf, (1,), np.float32),
                "gains": spaces.Box(0, np.inf, (k, 2), np.float32),
            }
        )
        self._done = True

    def _observe(self):
        new = self.catch & ~self.covered
        self.gains = np.column_stack(
            [new @ self.pop / max(1, self.pop.sum()), new @ self.flow / 2]
        ).astype("f")
        return dict(
            route_costs=self.cost.copy(),
            built_routes=self.built.copy(),
            budget=np.array([self.budget], "f"),
            gains=self.gains.copy(),
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.budget = self.city.cfg.budget
        self.built = np.zeros(self.k, bool)
        self.covered = np.zeros(self.city.water.size, bool)
        self.steps = 0
        self._done = False
        return self._observe(), {"data_label": self.city.cfg.data_label}

    def action_masks(self):
        return (
            np.r_[True, ~self.built & (self.cost <= self.budget + 1e-7)]
            if not self._done
            else np.zeros(self.k + 1, bool)
        )

    def step(self, action):
        valid(self, action)
        terms = dict(accessibility=0.0, ridership=0.0, cost=0.0)
        if action:
            r = int(action) - 1
            self.built[r] = True
            self.covered |= self.catch[r]
            self.budget = max(0.0, self.budget - float(self.cost[r]))
            terms.update(
                accessibility=float(self.gains[r, 0]),
                ridership=float(self.gains[r, 1]),
                cost=-0.35 * float(self.cost[r]),
            )
        self.steps += 1
        end = not bool(self.action_masks()[1:].any())
        limit = self.steps >= self.k and not end
        self._done = end or limit
        return (
            self._observe(),
            sum(terms.values()),
            end,
            limit,
            dict(
                reward_terms=terms, selected_action=int(action), data_label=self.city.cfg.data_label
            ),
        )

    def handoff(self):
        s = self.state.copy()
        s.budget = self.budget
        links = set()
        for r in np.flatnonzero(self.built):
            p = self.paths[r]
            links.update(zip(p, p[1:]))
            links.update(zip(p[1:], p))
        for e, pair in enumerate(s.edge_index.T):
            if tuple(pair) in links:
                s.edge_time_min[e] *= 0.45
        return s


class Features(gym.Wrapper):
    """Local node or mean route features. Mean aggregation commutes with path pooling."""

    def __init__(self, env, graph):
        super().__init__(env)
        c = env.city
        self.zoning = isinstance(env, ZoningEnv)
        x = np.column_stack([c.nodes, c.mean]) if graph else c.nodes
        if self.zoning:
            self.x = x
            shape = (1, x.shape[1] + 5)
        else:
            self.x = np.stack([x[p].mean(0) for p in env.paths])
            shape = (env.k, x.shape[1] + 5)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape, np.float32)

    def action_masks(self):
        return self.env.action_masks()

    def features(self):
        e = self.env
        if e._done:
            return np.zeros(self.observation_space.shape, "f")
        if self.zoning:
            i = e._cursor()
            near = e._land_use.ravel()[e.city.adj[i]]
            counts = np.bincount(near[near >= 0], minlength=5) / 4
            return np.r_[self.x[i], counts].astype("f")[None]
        return np.column_stack(
            [self.x, e.cost, e.built, e.gains, np.full(e.k, e.budget)]
        ).astype("f")

    def reset(self, **kwargs):
        _, info = self.env.reset(**kwargs)
        return self.features(), info

    def step(self, action):
        _, *rest = self.env.step(action)
        return (self.features(), *rest)
