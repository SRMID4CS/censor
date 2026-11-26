"""Run a Hydra-composed flat config through the shared run loop (replaces the step-2 runpy seam).

The flat config is written to a YAML and passed as `--config`, because the run loop reads its config from
that file and `save_experiment_config` re-reads it — keeping the file round trip makes this path identical
to the legacy shell wrappers (proved on the golden set).
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import yaml

VARIANTS = ("joint", "mm")


def write_flat_config(flat_config: dict[str, Any], config_out: Path | None = None) -> Path:
    if config_out is None:
        fd = tempfile.NamedTemporaryFile(prefix="run_attack_", suffix=".yml", delete=False, mode="w",
                                         encoding="utf-8")
        yaml.dump(flat_config, fd)
        fd.close()
        return Path(fd.name)
    config_out.parent.mkdir(parents=True, exist_ok=True)
    config_out.write_text(yaml.dump(flat_config), encoding="utf-8")
    return config_out


def run_flat(flat_config: dict[str, Any], argv: list[str], variant: str,
             config_out: Path | None = None, hydra: dict[str, Any] | None = None) -> None:
    """`hydra` = {"config_yaml", "overrides"}: written to the run dir as config.yaml / config.txt (step 5)."""
    if variant not in VARIANTS:
        raise ValueError(f"_meta.variant must be one of {VARIANTS}, got {variant!r}")
    path = write_flat_config(flat_config, config_out)
    from .attack_run import main            # heavy imports (torch, models) only when actually running
    main(variant=variant, argv=["--config", str(path), *argv], hydra=hydra)
