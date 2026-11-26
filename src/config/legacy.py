"""Adapter: a composed Hydra config -> the exact flat dict + FedCola argv the legacy entry scripts consume.

Per docs/PHASE1_REFACTOR_PLAN.md §1.2, Phase-1 introduces the composition/registry/gates/records layer while
the *values* still come from the committed flat YAMLs (the value floor), overlaid with the clean deltas the
new groups express (budgets, seq_len, victim, DCBA as (total,peak,sigma), CLIP method, paths). This makes
bit-identity against the golden baseline near-automatic; later Phase-1 steps migrate values out of the floor
into pure Hydra groups one at a time, each re-proven IDENTICAL.

A composed config carries:
  legacy_base   stem of the committed YAML under the repo root (e.g. 'configs_joint_biggan_fedcola_cifar100_mm_img_txt')
  override      flat keys to overlay on the floor (the owner's config-level knobs + budget shrinks); may hold
                a `dcba` block that becomes `steps`
  _meta         Hydra/runtime-only: `cli` (ordered flag->value), `cli_list` (flag->nargs list); stripped here

`to_legacy(cfg) -> (flat_config, argv)`:
  flat_config   the dict written as the run's YAML and read by run_joint_mm_rec.py / run_mm_rec.py
  argv          the FedCola CLI token list (everything after `--config <path>`)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from omegaconf import DictConfig, OmegaConf

from .dcba import resolve_steps

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_floor(stem: str) -> dict[str, Any]:
    """Load a committed flat config by stem, with the entry scripts' own loader (yaml.FullLoader)."""
    path = PROJECT_ROOT / f"{stem}.yml"
    if not path.is_file():
        raise FileNotFoundError(f"legacy_base {stem!r} -> {path} not found")
    with open(path, "r") as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def to_legacy(cfg: DictConfig) -> tuple[dict[str, Any], list[str]]:
    container: dict[str, Any] = OmegaConf.to_container(cfg, resolve=True)  # type: ignore[assignment]
    meta = container.pop("_meta", {}) or {}
    stem = container.pop("legacy_base")
    override: dict[str, Any] = container.pop("override", {}) or {}

    flat = load_floor(stem)

    if "dcba" in override:
        dcba = override.pop("dcba")
        if dcba is not None:
            override["steps"] = resolve_steps(dcba)

    for key, value in override.items():
        if key.startswith("_add_"):          # explicit "this key is absent from the floor" (B31 class)
            real = key[len("_add_"):]
            flat[real] = value
        else:
            if key not in flat:
                raise KeyError(f"override {key!r} is not a key of {stem}.yml; prefix with _add_ to add it "
                               "(it will be recorded as a stale-config fix, ledger B31)")
            flat[key] = value

    argv = _build_argv(meta)
    return flat, argv


def _build_argv(meta: dict[str, Any]) -> list[str]:
    argv: list[str] = []
    for flag, value in (meta.get("cli") or {}).items():
        if value is True:
            argv.append(flag)
        elif value is False or value is None:
            continue
        else:
            argv += [flag, str(value)]
    for flag, values in (meta.get("cli_list") or {}).items():
        if values:
            argv += [flag, *[str(v) for v in values]]
    return argv
