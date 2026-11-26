"""Phase-1 config system: compose the Hydra tree, flatten to the legacy dict + argv, validate.

See docs/PHASE1_REFACTOR_PLAN.md §1.1-1.4. The composed config keeps flat keys (groups set global keys), so
`to_legacy` is near-identity and bit-identity against the golden baseline is cheap to prove.
"""
from __future__ import annotations

from .compose import compose_attack
from .dcba import gaussian_steps, resolve_steps, uniform_steps
from .legacy import to_legacy
from .validate import validate_legacy_cfg

__all__ = ["compose_attack", "to_legacy", "validate_legacy_cfg",
           "gaussian_steps", "uniform_steps", "resolve_steps"]
