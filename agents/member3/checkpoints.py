"""Append-only checkpoints for local training, including legacy save recovery."""

import io
import json
import time
import warnings
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile, ZipFile
from zlib import error as CompressionError


def retry_io(operation):
    """Allow short-lived Windows file locks to clear. Propagate persistent errors."""
    for wait in (0.10, 0.25, 0.50, 1.00, 2.00):
        try:
            return operation()
        except PermissionError:
            time.sleep(wait)
    return operation()


def _metadata(raw):
    """Inspect the ZIP structure before passing a trusted local file to SB3."""
    with ZipFile(io.BytesIO(raw)) as archive:
        required = {"data", "policy.pth", "policy.optimizer.pth", "pytorch_variables.pth"}
        if not required.issubset(archive.namelist()) or archive.testzip() is not None:
            raise BadZipFile("incomplete checkpoint")
        data = json.loads(archive.read("data"))
    history, meta, steps = data["history"], data["run_meta"], data["num_timesteps"]
    if not isinstance(meta, dict) or not isinstance(history, list) or not history:
        raise ValueError("missing run metadata or history")
    if steps != history[-1]["steps"] or len(history) != history[-1]["epoch"]:
        raise ValueError("inconsistent training history")
    if steps != len(history) * meta["n_steps"]:
        raise ValueError("inconsistent step count")
    return steps, meta


def save_checkpoint(model, folder: Path):
    """Finish serialization in memory. Never rename or overwrite an earlier ZIP."""
    buf = io.BytesIO()
    model.save(buf)
    payload = buf.getvalue()
    steps, _ = _metadata(payload)

    def write():
        path = folder / f"step-{steps:010d}-{uuid4().hex[:10]}.zip"
        with path.open("xb") as f:
            f.write(payload)
        return path

    return retry_io(write)


def latest_checkpoint(folder: Path, expected=None):
    """Rank by completed steps, not file times, which can change during sync."""
    candidates = [folder / "latest.zip", folder / "next.zip"]
    candidates.extend(sorted(folder.glob("step-*.zip")))
    best, best_steps = None, -1
    for path in candidates:
        try:
            payload = retry_io(path.read_bytes)
        except FileNotFoundError:
            continue
        try:
            steps, meta = _metadata(payload)
        except (BadZipFile, CompressionError, EOFError, ValueError, TypeError, KeyError, IndexError) as exc:
            warnings.warn(f"Skipping incomplete checkpoint {path} ({exc})", stacklevel=2)
            continue
        if expected is not None and meta != expected:
            raise ValueError(f"Configuration mismatch in {path}. Choose a fresh --out.")
        if steps >= best_steps:
            best_steps, best = steps, path
    return best
