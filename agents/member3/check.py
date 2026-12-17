"""Regression and interface tests for stage 1 and 2."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .city import City, Config
from .envs import Features, TransitEnv, ZoningEnv


class TestMember3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = City(Config())

    def test_episodes(self):
        for cls in (ZoningEnv, TransitEnv):
            e = cls(self.c)
            first, _ = e.reset(seed=42)
            self.assertTrue(e.observation_space.contains(first))
            for a in np.flatnonzero(e.action_masks()):
                obs, _ = e.reset(seed=42)
                for key in obs:
                    np.testing.assert_array_equal(obs[key], first[key])
                e.step(int(a))
            e.reset(seed=42)
            rng = np.random.default_rng(42)
            with self.assertRaises(ValueError):
                e.step(e.action_space.n)
            visited = []
            for _ in range(self.c.water.size + e.action_space.n):
                a = int(rng.choice(np.flatnonzero(e.action_masks())))
                obs, r, end, limit, info = e.step(a)
                self.assertTrue(e.observation_space.contains(obs))
                self.assertIsInstance(r, float)
                self.assertTrue(np.isfinite(r))
                self.assertAlmostEqual(r, sum(info["reward_terms"].values()))
                self.assertTrue(
                    all(type(t) is float for t in info["reward_terms"].values())
                )
                if cls is ZoningEnv:
                    visited.append(
                        np.ravel_multi_index(info["assigned_cell"], self.c.water.shape)
                    )
                if end or limit:
                    break
            self.assertFalse(e.action_masks().any())
            with self.assertRaises(RuntimeError):
                e.step(0)
            if cls is ZoningEnv:
                np.testing.assert_array_equal(visited, self.c.ids)
                self.assertTrue((obs["land_use"][self.c.water] == -1).all())
                self.assertEqual(obs["land_use"].dtype, np.int64)
                self.assertEqual(obs["water"].dtype, bool)
                self.assertEqual(obs["embeddings"].dtype, np.float32)
            else:
                self.assertGreaterEqual(e.budget, 0)
                self.assertAlmostEqual(
                    e.budget + float(e.cost[e.built].sum()), self.c.cfg.budget, places=6
                )

    def test_budget(self):
        e = TransitEnv(City(Config(budget=0.4)))
        e.reset()
        e.step(1)
        self.assertFalse(e.action_masks()[1])
        self.assertFalse(e.action_masks()[-1])
        for a in [1, e.k]:
            with self.assertRaises(ValueError):
                e.step(a)
        e = TransitEnv(City(Config(budget=0)))
        e.reset()
        self.assertEqual(e.action_masks().sum(), 1)
        self.assertTrue(e.step(0)[2])

    def test_pipeline(self):
        e = ZoningEnv(self.c)
        e.reset()
        for i in self.c.ids:
            obs, *_ = e.step(int(self.c.rule[i]))
        bus = TransitEnv(self.c, obs["land_use"])
        bus.reset()
        bus.step(1)
        s = bus.handoff()
        self.assertEqual(s.demand.shape, (self.c.water.size,) * 2)
        self.assertLess(s.edge_time_min.min(), 3.0)
        self.assertEqual(s.budget, bus.budget)
        for p in bus.paths:
            self.assertTrue(all(j in self.c.adj[i] for i, j in zip(p, p[1:])))
        for cls in (ZoningEnv, TransitEnv):
            for g in [True, False]:
                wrapper = Features(cls(self.c), g)
                self.assertTrue(wrapper.observation_space.contains(wrapper.reset()[0]))

    def test_inputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez(root / "city_seed0.npz", water=self.c.water)
            for source, name in [("random", "random_s0_"), ("real", "")]:
                cfg = Config(embedding_source=source, data_dir=tmp)
                with self.assertRaises(FileNotFoundError):
                    City(cfg)
                np.save(root / f"embeddings_{name}city0.npy", self.c.emb + 1)
                self.assertTrue((City(cfg).emb == 1).all())
            self.assertTrue(City(Config(embedding_source="handcrafted")).emb.any())
            np.savez(
                root / "map.npz",
                water=self.c.water,
                outside=self.c.water,
                street=~self.c.water,
            )
            self.assertEqual(
                len(City(Config(map_path=str(root / "map.npz"))).ids), len(self.c.ids)
            )
            np.savez(root / "city_seed0.npz", water=~self.c.water)
            with self.assertRaises(ValueError):
                City(cfg)


if __name__ == "__main__":
    unittest.main(verbosity=2)
