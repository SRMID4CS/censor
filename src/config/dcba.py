"""DCBA per-layer iteration budget (paper Eq. dcba-exp).

Single source of truth for the GIFD `steps` list. Phase-0 verified that all 15 hand-typed `steps:` lists in
the committed configs regenerate from `(total, peak_layer, sigma)` with L1 difference 0
(docs/PHASE0_SURVEY.md §9, probe_dcba.py). This module is that generator; a test pins the regeneration so the
refactor can express `steps` as three numbers while `to_legacy` still emits the byte-identical list.

    i_l = round( total * exp(-(l - peak)^2 / (2 sigma^2)) / Z ),  l = 1..L,  Z = sum_j exp(...)
"""
from __future__ import annotations

import math


def gaussian_steps(total: int, peak_layer: int, sigma: float, n_layers: int = 13) -> list[int]:
    """Gaussian-weighted budget over layers 1..n_layers, peaked at `peak_layer` (1-indexed)."""
    weights = [math.exp(-((l - peak_layer) ** 2) / (2 * sigma ** 2)) for l in range(1, n_layers + 1)]
    z = sum(weights)
    return [round(total * w / z) for w in weights]


def uniform_steps(total: int, n_layers: int = 13) -> list[int]:
    """Uniform budget: `round(total / n_layers)` per layer (matches GIFD's `[1000]*13` and the smoke `[2]*13`)."""
    return [round(total / n_layers)] * n_layers


def resolve_steps(spec: dict, n_layers: int = 13) -> list[int]:
    """Turn a `dcba:` config block into the `steps` list.

    spec['mode']: 'explicit' (use spec['steps'] verbatim), 'uniform' (spec['total']), or
    'gaussian' (spec['total'], spec['peak_layer'], spec['sigma']).
    """
    mode = spec["mode"]
    if mode == "explicit":
        return list(spec["steps"])
    if mode == "uniform":
        return uniform_steps(int(spec["total"]), n_layers)
    if mode == "gaussian":
        return gaussian_steps(int(spec["total"]), int(spec["peak_layer"]), float(spec["sigma"]), n_layers)
    raise ValueError(f"unknown dcba mode {mode!r} (expected explicit | uniform | gaussian)")
