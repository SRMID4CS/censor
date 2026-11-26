"""Phase-1 config system: compose the Hydra tree, flatten to the legacy dict + argv, validate.

See docs/PHASE1_REFACTOR_PLAN.md §1.1-1.4 and §6.7. Groups carry the legacy flat key names under `<group>.flat`
(one owner group per key), so `to_legacy` is a checked merge and bit-identity against the golden baseline is cheap to prove.
"""
from __future__ import annotations

from .compose import compose_attack
from .dcba import gaussian_steps, resolve_steps, uniform_steps
from .legacy import to_legacy, variant_of
from .validate import validate_legacy_cfg

__all__ = ["compose_attack", "to_legacy", "variant_of", "validate_legacy_cfg",
           "gaussian_steps", "uniform_steps", "resolve_steps"]
