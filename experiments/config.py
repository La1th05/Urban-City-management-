"""Experiment configuration schema with provenance validation and settings snapshot."""

from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from common import get_settings

VALID_DATA_LABELS = ("synthetic", "composed", "real-city")
VALID_EMBEDDING_SOURCES = ("real", "random", "handcrafted", "none", "stub")
VALID_ENCODER_MODES = ("frozen", "finetuned", "none")
VALID_POLICY_ARCHS = ("heuristic", "mlp", "gnn")
VALID_COUPLINGS = ("isolated", "integrated")


def get_grid_settings() -> dict[str, int]:
    """Read H, W, T, C, D from common.get_settings() without hardcoding."""
    raw = get_settings()
    keys = ("H", "W", "T", "C", "D")
    return {k: int(raw[k]) if isinstance(raw, dict) else int(getattr(raw, k)) for k in keys}


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuration for a single multi-seed experiment variant."""

    experiment_name: str
    stage: str
    policy_name: str
    data_label: str = "synthetic"
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    embedding_source: str = "none"
    encoder_mode: str = "none"
    policy_arch: str = "heuristic"
    coupling: str = "isolated"
    output_dir: str = "outputs/experiments"
    notes: str = ""

    def __post_init__(self) -> None:
        if self.data_label not in VALID_DATA_LABELS:
            raise ValueError(
                f"data_label must be one of {VALID_DATA_LABELS}, got {self.data_label!r}."
            )
        if self.embedding_source not in VALID_EMBEDDING_SOURCES:
            raise ValueError(
                f"embedding_source must be one of {VALID_EMBEDDING_SOURCES}, "
                f"got {self.embedding_source!r}."
            )
        if self.embedding_source == "stub":
            warnings.warn(
                "embedding_source='stub' uses random noise. "
                "Use for plumbing tests only; draw no training conclusions.",
                UserWarning,
                stacklevel=2,
            )
        if self.encoder_mode not in VALID_ENCODER_MODES:
            raise ValueError(f"Invalid encoder_mode: {self.encoder_mode!r}")
        if self.policy_arch not in VALID_POLICY_ARCHS:
            raise ValueError(f"Invalid policy_arch: {self.policy_arch!r}")
        if self.coupling not in VALID_COUPLINGS:
            raise ValueError(f"Invalid coupling: {self.coupling!r}")
        if not self.seeds:
            raise ValueError("seeds must contain at least one integer seed.")
        object.__setattr__(self, "seeds", tuple(int(s) for s in self.seeds))

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        data = asdict(self)
        data["seeds"] = list(self.seeds)
        return data

    def save_json(self, path: str | Path) -> Path:
        """Write config to JSON and return the written path."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load_json(cls, path: str | Path) -> ExperimentConfig:
        """Load and validate an ExperimentConfig from JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data["seeds"] = tuple(int(s) for s in data["seeds"])
        return cls(**data)


def make_run_key(cfg: ExperimentConfig, seed: int) -> str:
    """Unique deterministic key identifying one (variant, seed) run."""
    return "|".join(
        [
            cfg.experiment_name,
            cfg.stage,
            cfg.policy_name,
            cfg.data_label,
            cfg.embedding_source,
            cfg.encoder_mode,
            cfg.policy_arch,
            cfg.coupling,
            str(int(seed)),
        ]
    )
