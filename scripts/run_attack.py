"""Hydra entry point for the multimodal gradient-inversion attack (Phase-1 single front-end).

Composes the `configs/` tree, flattens it to the legacy flat config + FedCola argv (src.config.to_legacy),
validates, and runs the shared run loop (src.pipeline.attack_run) with the variant the attack group selects
(`attack.variant`: joint | mm). Bit-identity against the golden baseline: tests/config/test_adapter_equality.py
and scripts/verify_refactor_equivalence.py.

    # env: WSL + censor conda env
    python scripts/run_attack.py model=fedcola_d6 targets=coco_mm attack=cxgia
    python scripts/run_attack.py paths=aws_g6 model=fedcola_d12 targets=cifar100_mm attack=gifd
    python scripts/run_attack.py experiment=golden_G1 override.restarts=4 +override.output_dir=/tmp/x
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from omegaconf import OmegaConf  # noqa: E402

from src.config import compose_attack, to_legacy, validate_legacy_cfg, variant_of  # noqa: E402
from src.pipeline.hydra_run import run_flat  # noqa: E402


def main(overrides: list[str] | None = None) -> None:
    overrides = sys.argv[1:] if overrides is None else list(overrides)
    cfg = compose_attack(overrides=overrides)
    variant = variant_of(cfg)
    flat, argv = to_legacy(cfg)
    validate_legacy_cfg(flat)
    print(f"[run_attack] variant={variant} model={cfg.model.name} targets={cfg.targets.name} attack={cfg.attack.name} "
          f"dataset={flat.get('dataset')} model={flat.get('model')} optim={flat.get('optim')}")
    run_flat(flat, argv, variant,
             hydra={"config_yaml": OmegaConf.to_yaml(cfg, resolve=True), "overrides": overrides})


if __name__ == "__main__":
    main()
