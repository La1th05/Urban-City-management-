"""Offline checks for input identity and experiment accounting."""

import csv
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .audit import close, indexed
from .city import City, Config
from .envs import TransitEnv, ZoningEnv


class TestAblation(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = City(Config())
        self.meta = self.root / "city_seed0.npz"
        np.savez(self.meta, water=self.base.water)

    def city(self, source):
        return City(Config(embedding_source=source, data_dir=str(self.root)))

    def test_image_modes(self):
        for i, (source, tag) in enumerate(
            [("real", ""), ("random", "random_s0_"), ("handcrafted", "handcrafted_")], 1
        ):
            values = np.full_like(self.base.emb, i)
            np.save(self.root / f"embeddings_{tag}city0.npy", values)
            city = self.city(source)
            np.testing.assert_array_equal(city.emb, values)
            np.testing.assert_array_equal(city.infra, self.base.infra)
            np.testing.assert_array_equal(city.suit, self.base.suit)
            self.assertFalse(city.nodes[city.water.ravel()].any())
            for env in [ZoningEnv(city), TransitEnv(city)]:
                _, info = env.reset(seed=0)
                self.assertEqual(info["data_label"], "composed")
                self.assertEqual(env.step(0)[-1]["data_label"], "composed")
        self.assertFalse(self.city("none").emb.any())
        self.assertEqual(self.base.cfg.data_label, "synthetic")

    def test_no_fallback_or_cross_map(self):
        np.save(self.root / "embeddings_stub.npy", self.base.emb + 1)
        with self.assertRaises(FileNotFoundError):
            self.city("handcrafted")
        target = self.root / "embeddings_handcrafted_city0.npy"
        np.save(target, self.base.emb + 1)
        np.savez(self.meta, water=~self.base.water)
        with self.assertRaises(ValueError):
            self.city("handcrafted")
        np.savez(self.meta, water=self.base.water, land_use=np.full(self.base.water.shape, 9))
        with self.assertRaises(ValueError):
            self.city("handcrafted")
        np.savez(self.meta, water=self.base.water)
        np.save(target, np.full_like(self.base.emb, np.nan))
        with self.assertRaises(ValueError):
            self.city("handcrafted")

    def test_report_accounting(self):
        path = self.root / "test.csv"
        keys = list(product(["mlp", "gnn"], ["0", "1"]))
        for payload in [keys, keys[:-1], [*keys, keys[0]]]:
            with path.open("w", newline="") as f:
                csv.writer(f).writerows([["model", "seed"], *payload])
            if payload == keys:
                self.assertEqual(set(indexed(path, ("model", "seed"), keys)), set(keys))
            else:
                with self.assertRaises(ValueError):
                    indexed(path, ("model", "seed"), keys)
        for v in ("nan", "inf", "-inf", "1"):
            with self.assertRaises(ValueError):
                close(v, 0.5, "expected rejection")


if __name__ == "__main__":
    unittest.main()
