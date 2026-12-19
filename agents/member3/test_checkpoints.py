"""Run with python -m unittest agents.member3.test_checkpoints."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from .checkpoints import latest_checkpoint, retry_io, save_checkpoint


class Fixture:
    def __init__(self, step):
        self.step = step

    def save(self, stream):
        record = {
            "history": [{"epoch": i, "steps": i} for i in range(1, self.step + 1)],
            "num_timesteps": self.step,
            "run_meta": {"n_steps": 1},
        }
        with ZipFile(stream, "w") as z:
            z.writestr("data", json.dumps(record))
            for key in ("policy.pth", "policy.optimizer.pth", "pytorch_variables.pth"):
                z.writestr(key, b"fixture")


class TestCheckpoints(unittest.TestCase):
    def test_recover_after_denied_replace(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            Fixture(1).save(folder / "latest.zip")
            Fixture(2).save(folder / "next.zip")
            previous = {f: f.read_bytes() for f in folder.iterdir()}
            with patch("os.replace", side_effect=PermissionError("WinError 5")):
                self.assertEqual(latest_checkpoint(folder).name, "next.zip")
                new = save_checkpoint(Fixture(3), folder)
                self.assertEqual(latest_checkpoint(folder), new)
            for file, data in previous.items():
                self.assertEqual(file.read_bytes(), data)

    def test_partial_files_and_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.assertIsNone(latest_checkpoint(folder))
            (folder / "next.zip").write_bytes(b"partial")
            with self.assertWarns(UserWarning):
                self.assertIsNone(latest_checkpoint(folder))
            Fixture(1).save(folder / "latest.zip")
            with self.assertWarns(UserWarning):
                self.assertEqual(latest_checkpoint(folder).name, "latest.zip")
            with self.assertRaises(ValueError):
                latest_checkpoint(folder, expected={"n_steps": 2})

    def test_transient_permission_error(self):
        with patch("time.sleep"), patch.object(
            Path, "read_bytes", side_effect=[PermissionError(), b"ok"]
        ):
            self.assertEqual(retry_io(Path("fixture").read_bytes), b"ok")


if __name__ == "__main__":
    unittest.main()
