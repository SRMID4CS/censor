"""Adapter: a composed Hydra config -> the exact flat dict + FedCola argv the shared run loop consumes.

Since Phase-1 step 7 the values come from the clean groups (configs/{paths,model,targets,attack}/ and `run`), not
from a committed flat YAML. Each group contributes:

  <group>.flat      legacy flat keys (the names the run loop and reconstructors read). Every key is owned by exactly
                    ONE group — a key set by two groups is an error, so groups stay orthogonal:
                      paths   output_dir, model_load_dir, data_path
                      targets model (client type), dataset, target_id, target_id_increment, num_exp, ...
                      attack  method, budgets, regularisers, CLIP block, GIFD block (+ `dcba` -> `steps`), seed
                      run     exp_name
  model.cli / targets.cli / targets.cli_list
                    FedCola CLI flags (victim, --seq_len, client list); a flag set twice (also vs _meta.cli) is an error
  attack.variant    run-loop variant: joint (MultimodalJointGradientReconstructor) | mm (GradientReconstructor)

Then the experiment's `override:` deltas apply (unknown key -> KeyError; `_add_<key>` adds one; `dcba` -> `steps`).
`???` values (owner-mandatory, e.g. the IG budget) raise at resolve time instead of reaching a run.

`to_legacy(cfg) -> (flat_config, argv)`; `variant_of(cfg)`. Proofs: tests/config/test_adapter_equality.py (golden
presets == golden/<run>/config.yml + argv) and tests/config/test_groups_reproduce_floors.py (the groups reproduce
each committed flat YAML they were derived from).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from omegaconf import DictConfig, OmegaConf

from .dcba import resolve_steps

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FLAT_SECTIONS = ("paths", "model", "targets", "attack", "run")
CLI_SECTIONS = ("model", "targets")
VARIANTS = ("joint", "mm")


def load_floor(stem: str) -> dict[str, Any]:
    """Load a committed flat config by stem, with the entry scripts' own loader (yaml.FullLoader)."""
    path = PROJECT_ROOT / f"{stem}.yml"
    if not path.is_file():
        raise FileNotFoundError(f"{stem!r} -> {path} not found")
    with open(path, "r") as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def _container(cfg: DictConfig) -> dict[str, Any]:
    # throw_on_missing: without it OmegaConf returns the literal string '???' for an unset mandatory value
    return OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)  # type: ignore[return-value]


def _dcba_to_steps(flat: dict[str, Any], where: str) -> None:
    if "dcba" in flat:
        if "steps" in flat:
            raise ValueError(f"{where} sets both `dcba` and `steps`; give one")
        dcba = flat.pop("dcba")
        flat["steps"] = resolve_steps(dcba) if dcba is not None else []


def assemble_flat(container: dict[str, Any]) -> dict[str, Any]:
    if "legacy_base" in container:
        raise ValueError("`legacy_base` was removed in Phase-1 step 7: values come from the model/targets/attack groups. "
                         "To run a committed flat YAML as-is use the legacy shims (run_joint_mm_rec.py --config ...).")
    flat: dict[str, Any] = {}
    owner: dict[str, str] = {}
    for section in FLAT_SECTIONS:
        part = dict(((container.get(section) or {}).get("flat")) or {})
        _dcba_to_steps(part, f"{section}.flat")
        for key, value in part.items():
            if key in owner:
                raise ValueError(f"flat key {key!r} is set by both {owner[key]} and {section}; each key has one owner group")
            owner[key] = section
            flat[key] = value
    return flat


def apply_override(flat: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    override = dict(override or {})
    _dcba_to_steps(override, "override")
    for key, value in override.items():
        if key.startswith("_add_"):          # explicit "this key is absent from the groups"
            real = key[len("_add_"):]
            if real in flat:
                raise KeyError(f"override {key!r}: {real!r} already exists — override it directly")
            flat[real] = value
        else:
            if key not in flat:
                raise KeyError(f"override {key!r} is not a key of the composed config; typo? (prefix with _add_ "
                               "to add a key on purpose)")
            flat[key] = value
    return flat


def build_cli(container: dict[str, Any]) -> tuple[dict[str, Any], dict[str, list]]:
    meta = container.get("_meta") or {}
    cli: dict[str, Any] = dict(meta.get("cli") or {})
    cli_list: dict[str, list] = dict(meta.get("cli_list") or {})
    src = {flag: "_meta.cli" for flag in cli} | {flag: "_meta.cli_list" for flag in cli_list}
    for section in CLI_SECTIONS:
        sec = container.get(section) or {}
        for name, target in (("cli", cli), ("cli_list", cli_list)):
            for flag, value in (sec.get(name) or {}).items():
                if flag in src:
                    raise ValueError(f"FedCola flag {flag} is set by both {src[flag]} and {section}.{name}")
                src[flag] = f"{section}.{name}"
                target[flag] = value
    return cli, cli_list


def variant_of(cfg: DictConfig) -> str:
    variant = OmegaConf.select(cfg, "attack.variant")
    if variant not in VARIANTS:
        raise ValueError(f"attack.variant must be one of {VARIANTS}, got {variant!r}")
    return variant


def to_legacy(cfg: DictConfig) -> tuple[dict[str, Any], list[str]]:
    container = _container(cfg)
    flat = apply_override(assemble_flat(container), container.get("override") or {})
    cli, cli_list = build_cli(container)
    return flat, _build_argv({"cli": cli, "cli_list": cli_list})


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
