"""Synthetic proxy simulator and integration boundaries for stages 1 and 2."""

import warnings
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from common import get_settings
from encoders.city_tiles import make_land_use_map
from encoders.stub_embeddings import get_embeddings

# An imported street network smaller than this (cells in its largest connected piece) cannot
# carry k distinct routes, so transit falls back to the full land grid with a warning.
MIN_STREET_CELLS = 12


@dataclass(frozen=True)
class Config:
    city_seed: int = 0
    k: int = 8
    budget: float = 1.0
    embedding_source: str = "none"
    encoder_seed: int = 0
    map_path: str = ""
    data_dir: str = "data"

    @property
    def data_label(self):
        # Image patches come from EuroSAT. Rewards always use the synthetic proxy.
        return "synthetic" if self.embedding_source == "none" else "composed"


@dataclass
class CityState:
    land_use: np.ndarray
    water: np.ndarray
    population: np.ndarray
    jobs: np.ndarray
    demand: np.ndarray
    edge_index: np.ndarray
    edge_time_min: np.ndarray
    edge_cost: np.ndarray
    fare: float
    congestion_charge: float
    asset_condition: np.ndarray
    budget: float

    def copy(self):
        from copy import deepcopy

        return deepcopy(self)

    def stage34(self):
        from agents.stage34_sim import StandInCityState

        return StandInCityState(**vars(self.copy()))


class City:
    def __init__(self, config):
        s = get_settings()
        h, w, d = s.H, s.W, s.D
        self.cfg = config
        if config.k < 1 or not np.isfinite(config.budget) or config.budget < 0:
            raise ValueError("Check k and budget")
        n = config.city_seed
        street = np.zeros((h, w), bool)
        street_edges = None
        if config.map_path:
            with np.load(config.map_path) as m:
                self.water = m["water"].astype(bool) | m["outside"].astype(bool)
                street = m["street"].astype(bool)
                if "edge_index" in m.files:
                    street_edges = m["edge_index"].astype(np.int64)
        else:
            _, self.water = make_land_use_map(h, w, seed=n)
            self.water = self.water.astype(bool)
        if self.water.shape != (h, w) or self.water.all() or street.shape != (h, w):
            raise ValueError("Invalid or empty map")
        self.ids = np.flatnonzero(~self.water.ravel())
        self.adj = [[] for _ in range(h * w)]
        for i in self.ids:
            r, c = divmod(int(i), w)
            for a, b in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= a < h and 0 <= b < w and not self.water[a, b]:
                    self.adj[i].append(a * w + b)
        # Transit routes and the exported road graph. Synthetic cities (and maps without a street
        # graph) use the full land grid exactly as before; imported maps use their streets.
        self.road_adj = self.adj
        self.on_streets = False
        self.route_warning = ""
        if street_edges is not None:
            self._use_streets(street_edges)
        y, x = np.mgrid[-1 : 1 : complex(h), -1 : 1 : complex(w)]
        radius = np.maximum(abs(x), abs(y))
        self.rule = np.where(radius < 0.3, 1, np.where(radius < 0.79, 0, 3)).ravel()
        rng = np.random.default_rng(n)
        access = np.clip(
            0.9 - 0.75 * radius + 0.2 * street + rng.normal(0, 0.06, (h, w)), 0, 1
        )
        coast = np.array([len(a) < 4 for a in self.adj]).reshape(h, w)
        road = np.maximum(street, np.minimum(abs(y), abs(x)) < 0.12)
        infra = np.stack([x, y, radius, access, coast, road], -1).astype("f")
        self.infra = infra.reshape(h * w, -1)
        emb = np.zeros((h, w, d), "f")
        source = config.embedding_source
        if source in ("real", "random", "handcrafted"):
            if config.map_path:
                raise ValueError("EuroSAT city exports do not correspond to app maps")
            root = Path(config.data_dir)
            tag = {
                "real": "",
                "random": f"random_s{config.encoder_seed}_",
                "handcrafted": "handcrafted_",
            }[source]
            path = root / f"embeddings_{tag}city{n}.npy"
            if n == 0 and source == "real" and not path.exists():
                path = root / "embeddings.npy"
            with np.load(root / f"city_seed{n}.npz", allow_pickle=False) as meta:
                if not np.array_equal(meta["water"], self.water):
                    raise ValueError("City seed / water mismatch")
                if "land_use" in meta:
                    land, _ = make_land_use_map(h, w, seed=n)
                    if not np.array_equal(meta["land_use"], land):
                        raise ValueError("City seed / land use mismatch")
            emb = get_embeddings(str(path))
        elif source != "none":
            raise ValueError(source)
        if (
            emb.shape != (h, w, d)
            or emb.dtype != np.float32
            or not np.isfinite(emb).all()
        ):
            raise ValueError("Invalid embeddings")
        self.emb = emb
        self.nodes = np.concatenate([emb.reshape(h * w, d), self.infra], 1)
        self.nodes[self.water.ravel()] = 0
        self.mean = np.zeros_like(self.nodes)
        for i in self.ids:
            if self.adj[i]:
                self.mean[i] = self.nodes[self.adj[i]].mean(0)
        self.suit = np.stack(
            [
                1 - 2 * abs(access - 0.48),
                1.6 * access - 0.4,
                0.8 * road + 0.3 * radius - 0.25,
                radius * 0.85 + 0.25 * coast,
                0.65 * access + 0.25 * road + 0.1,
            ],
            -1,
        ).reshape(-1, 5)
        self.suit[self.water.ravel()] = 0

    def _use_streets(self, edges):
        """Route on the imported streets; connect every other land cell to its nearest street."""
        n = self.water.size
        land = ~self.water.ravel()
        radj = [[] for _ in range(n)]
        for a, b in edges.T.tolist():
            if land[a] and land[b] and a != b:
                if b not in radj[a]:
                    radj[a].append(b)
                if a not in radj[b]:
                    radj[b].append(a)
        seen, largest = set(), []
        for s in range(n):
            if radj[s] and s not in seen:
                comp, q = [s], deque([s])
                seen.add(s)
                while q:
                    for v in radj[q.popleft()]:
                        if v not in seen:
                            seen.add(v)
                            comp.append(v)
                            q.append(v)
                if len(comp) > len(largest):
                    largest = comp
        if len(largest) < max(MIN_STREET_CELLS, 2 * self.cfg.k):
            self.route_warning = (
                f"Street network too small ({len(largest)} connected street cells, "
                f"need {max(MIN_STREET_CELLS, 2 * self.cfg.k)}): transit uses the full grid."
            )
            warnings.warn(self.route_warning, stacklevel=3)
            return
        # Nearest street cell (of the main network) for every land cell, walking over land.
        nearest = np.full(n, -1, np.int64)
        dist = np.zeros(n, np.int64)
        q = deque(sorted(largest))
        nearest[list(q)] = list(q)
        while q:
            u = q.popleft()
            for v in self.adj[u]:
                if nearest[v] < 0:
                    nearest[v], dist[v] = nearest[u], dist[u] + 1
                    q.append(v)
        self.road_adj = radj
        self.street_nodes = np.array(sorted(seen), np.int64)
        self.nearest_street, self.street_dist = nearest, dist
        self.on_streets = True

    def _road_links(self):
        """(edge_index [2, E], minutes per link) for the exported road graph."""
        if not self.on_streets:
            edges = (
                np.array([(i, j) for i in self.ids for j in self.adj[i]], np.int64)
                .reshape(-1, 2)
                .T
            )
            return edges, np.full(edges.shape[1], 3, "f")
        pairs = {(i, j): 3.0 for i in range(len(self.road_adj)) for j in self.road_adj[i]}
        on_street = np.zeros(self.water.size, bool)
        on_street[self.street_nodes] = True
        for i in self.ids:  # access link from each off-street cell to its nearest street
            s = int(self.nearest_street[i])
            if not on_street[i] and s >= 0:
                minutes = 3.0 * float(self.street_dist[i])
                pairs[i, s] = pairs[s, i] = minutes
        keys = sorted(pairs)
        return np.array(keys, np.int64).reshape(-1, 2).T, np.array([pairs[k] for k in keys], "f")

    def state(self, plan):
        land = np.asarray(plan, dtype=np.int64).copy().reshape(self.water.shape)
        if np.any((land[~self.water] < 0) | (land[~self.water] > 4)):
            raise ValueError("Incomplete zoning plan")
        land[self.water] = 0
        pop = np.array([90, 10, 4, 0, 55], "f")[land] * (~self.water)
        jobs = np.array([8, 100, 70, 2, 48], "f")[land] * (~self.water)
        points = np.indices(land.shape).reshape(2, -1).T
        dist = np.abs(points[:, None] - points).sum(2)
        demand = np.outer(pop, jobs) * np.exp(-dist / 6)
        np.fill_diagonal(demand, 0)
        demand /= max(demand.sum(), 1)
        edges, minutes = self._road_links()
        ones = np.ones(edges.shape[1], "f")
        return CityState(
            land,
            self.water.copy(),
            pop,
            jobs,
            demand.astype("f"),
            edges,
            minutes,
            ones * 0.01,
            0.0,
            0.0,
            ones,
            self.cfg.budget,
        )

    def paths(self, state):
        # Diversify endpoints while retaining high-demand OD pairs.
        paths, used = [], set()
        flow = state.demand + state.demand.T
        for p in np.argsort(-flow.ravel(), kind="stable"):
            i, j = divmod(int(p), len(flow))
            if i >= j or flow[i, j] <= 0:
                continue
            if self.on_streets:  # high-demand cells board at their nearest street
                i, j = int(self.nearest_street[i]), int(self.nearest_street[j])
                if i < 0 or j < 0 or i == j:
                    continue
            if i in used or j in used:
                continue
            prev, q = {i: None}, deque([i])
            while q and j not in prev:
                u = q.popleft()
                for v in self.road_adj[u]:
                    if v not in prev:
                        prev[v] = u
                        q.append(v)
            if j not in prev:
                continue
            path = [j]
            while path[-1] != i:
                path.append(prev[path[-1]])
            if len(path) < 4 + len(paths) % 5:
                continue
            paths.append(path)
            used.update(path)
            if len(paths) == self.cfg.k:
                return paths
        raise ValueError(
            "Insufficient distinct connected OD pairs. Lower k or change plan."
        )
