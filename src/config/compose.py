"""Compose the attack config from the `configs/` Hydra tree (Hydra 1.3 compose API, no @hydra.main).

`compose_attack(overrides)` returns the composed DictConfig; `scripts/run_attack.py` and the tests both use
it. Kept separate from Hydra's decorator entry so tests can compose many configs in one process.
"""
from __future__ import annotations

from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


def compose_attack(overrides: list[str] | None = None, config_name: str = "default_attack") -> DictConfig:
    """Compose `configs/<config_name>.yaml` with CLI-style `overrides` (e.g. ['experiment=golden_G1'])."""
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return compose(config_name=config_name, overrides=list(overrides or []))
