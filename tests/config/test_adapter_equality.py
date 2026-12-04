"""T2: compose(experiment=golden_G<n>) -> to_legacy reproduces golden/<run>/config.yml and argv exactly.

The fast Phase-1 pre-check: it proves the new config tree yields the byte-identical flat config the legacy
entry scripts consumed in the golden baseline, WITHOUT running the attack. The full proof (bit-identical
outputs) is scripts/verify_refactor_equivalence.py after a capture through the new entry.

A run is checked only if golden/<run>/ exists and its preset configs/experiment/golden_G<n>.yaml exists, so
presets can be added incrementally.
"""
from __future__ import annotations

import json

import pytest
import yaml

from tests.conftest import PROJECT_ROOT
from src.attack.constants import LEGACY_PINS
from src.config import compose_attack, to_legacy

GOLDEN = PROJECT_ROOT / "golden"
EXP_DIR = PROJECT_ROOT / "configs" / "experiment"
IGNORED = {"output_dir"}          # capture location, excluded by the equivalence verifier too


def _cases():
    if not GOLDEN.is_dir():
        return []
    out = []
    for run_dir in sorted(GOLDEN.glob("G*")):
        token = run_dir.name.split("_")[0]            # 'G1'
        preset = EXP_DIR / f"golden_{token}.yaml"
        if (run_dir / "config.yml").exists() and preset.exists():
            out.append((run_dir.name, token))
    return out


CASES = _cases()


def _parse_argv(argv: list[str]) -> dict:
    """Parse FedCola argv to a namespace dict so order/representation differences are behaviourally ignored."""
    from src.pipeline.attack_run import build_parser      # the run loop's own parser (single definition)
    ns = build_parser().parse_args(["--config", "x", *argv])  # strict: unknown flags fail the test
    return vars(ns)


@pytest.mark.skipif(not CASES, reason="no golden runs with presets yet")
@pytest.mark.parametrize("run,token", CASES)
def test_t2_adapter_reproduces_golden_config(run: str, token: str):
    cfg = compose_attack(overrides=[f"experiment=golden_{token}"])
    flat, argv = to_legacy(cfg)

    golden_cfg = yaml.load((GOLDEN / run / "config.yml").read_text(encoding="utf-8"), Loader=yaml.FullLoader)
    # Phase 2: the presets add exactly the LEGACY_PINS (the pre-fix values of the new switches) — nothing else
    assert {k: flat.get(k) for k in LEGACY_PINS} == LEGACY_PINS
    got = {k: v for k, v in flat.items() if k not in IGNORED and k not in LEGACY_PINS}
    want = {k: v for k, v in golden_cfg.items() if k not in IGNORED and k not in LEGACY_PINS}
    assert got == want, {
        "only_in_new": {k: got[k] for k in got.keys() - want.keys()},
        "only_in_golden": {k: want[k] for k in want.keys() - got.keys()},
        "differ": {k: (got[k], want[k]) for k in got.keys() & want.keys() if got[k] != want[k]},
    }

    golden_argv = json.loads((GOLDEN / run / "spec.json").read_text(encoding="utf-8"))["argv"][3:]  # after entry --config <path>
    assert _parse_argv(argv) == _parse_argv(golden_argv)
