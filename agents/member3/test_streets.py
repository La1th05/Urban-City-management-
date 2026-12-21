"""python -m unittest agents.member3.test_streets"""

import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

from common import get_settings
from encoders.map_adapter import STREET, TERRAIN, adapt

from .city import City, Config
from .envs import TransitEnv
from .learn import play


def map_npz(folder, roads_every):
    s = get_settings()
    ch = np.full((s.H * 10, s.W * 10), TERRAIN, dtype=np.int64)
    for k in range(5, s.H * 10, roads_every):
        ch[k, :] = STREET
        ch[:, k] = STREET
    path = Path(folder) / f"map_{roads_every}.npz"
    np.savez(path, **adapt(ch, 2.0, s.H, s.W))
    return path


class StreetRoutingTest(unittest.TestCase):
    def test_routes_and_road_graph_follow_streets(self):
        with tempfile.TemporaryDirectory() as tmp:
            npz = map_npz(tmp, 30)
            city = City(Config(map_path=str(npz)))
            self.assertTrue(city.on_streets)
            streets = {tuple(e) for e in np.load(npz)["edge_index"].T.tolist()}
            env = TransitEnv(city)
            play(env, "greedy", 0)
            route_links = [l for p in env.paths for l in zip(p, p[1:])]
            self.assertTrue(route_links)
            self.assertTrue(all(l in streets for l in route_links))       # 100% on streets
            graph = {tuple(e) for e in env.state.edge_index.T.tolist()}
            self.assertTrue(streets <= graph)                              # exported graph has every street
            reach = {int(i) for e in graph for i in e}
            self.assertEqual(reach, set(city.ids.tolist()))               # every land cell is connected
            self.assertEqual(env.state.edge_time_min.shape, (env.state.edge_index.shape[1],))

    def test_too_few_streets_fall_back_to_grid_with_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            npz = map_npz(tmp, 10_000)                                     # a single street cross
            data = dict(np.load(npz))
            data["edge_index"] = data["edge_index"][:, :2]
            np.savez(npz, **data)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                city = City(Config(map_path=str(npz)))
            self.assertFalse(city.on_streets)
            self.assertIn("too small", city.route_warning)
            self.assertTrue(any("too small" in str(x.message) for x in w))
            self.assertIs(city.road_adj, city.adj)
            TransitEnv(city)                                               # still builds routes

    def test_synthetic_city_is_unchanged(self):
        city = City(Config(city_seed=0))
        self.assertFalse(city.on_streets)
        self.assertIs(city.road_adj, city.adj)
        state = city.state(city.rule)
        old = np.array([(i, j) for i in city.ids for j in city.adj[i]], np.int64).reshape(-1, 2).T
        np.testing.assert_array_equal(state.edge_index, old)
        self.assertTrue((state.edge_time_min == 3).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
