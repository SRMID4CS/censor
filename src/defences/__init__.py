"""Defences on the OBSERVED gradient (prep_experiments Phase C, F7; owner D6, 2026-12-10).

The attacker does not know about the defence and does not adapt: only the shared gradient the attack receives is
changed; the attack's own (dummy) gradient is untouched. The legacy `defense_method` key (defense.py) also changes
the dummy gradient inside the closure, so it is not used here (D4: defense.py stays as it is).

Flat keys (run loop, src/pipeline/attack_run.py):
  defence           none | dp_gauss | topk
  defence_strength  dp_gauss: z, noise std = z * C per coordinate;   topk: p, the percentage of entries kept per layer
  defence_clip      dp_gauss: C, the l2 clip of the whole gradient. A number, resolved at compose time from
                    configs/defence/dp_clip.yaml (median true-gradient norm over the pilot ids) when given as 'auto'.

p = 100, and z = 0 on a gradient with norm <= C, return the gradient unchanged (bit for bit); z = 0 above C only
rescales it (clipping without noise). The noise has its own torch.Generator seeded from the
attack seed and the target id, so the attack's random stream is the same with and without a defence.
CENSOR (orthogonal-subspace sampling) is in the backlog (owner 2026-12-10), not here.
"""
from __future__ import annotations

import math

import torch

from src.attack.constants import DEFENCES


def _total_norm(grads):
    return torch.norm(torch.stack([g.detach().float().norm() for g in grads])).item()


def dp_gauss(grads, clip, z, generator=None):
    """Clip the whole gradient to l2 norm `clip`, then add N(0, (z * clip)^2) to every coordinate."""
    if clip is None or not clip > 0:
        raise ValueError(f"dp_gauss needs a clip norm C > 0, got {clip!r}")
    norm = _total_norm(grads)
    scale = min(1.0, clip / (norm + 1e-12))
    out = [g * scale if scale < 1.0 else g.clone() for g in grads]
    if z > 0:
        std = z * clip
        out = [g + std * torch.randn(g.shape, generator=generator, device=g.device, dtype=g.dtype) for g in out]
    return out


def topk(grads, p):
    """Keep the ceil(p % * n) largest-magnitude entries of each layer, zero the rest (p = 100: unchanged)."""
    if not 0 < p <= 100:
        raise ValueError(f"topk needs 0 < p <= 100 (percent kept), got {p!r}")
    if p >= 100:
        return [g.clone() for g in grads]
    out = []
    for g in grads:
        flat = g.reshape(-1)
        k = max(1, math.ceil(p / 100.0 * flat.numel()))
        idx = flat.abs().topk(k, sorted=False).indices
        kept = torch.zeros_like(flat)
        kept[idx] = flat[idx]
        out.append(kept.view_as(g))
    return out


def noise_seed(attack_seed, target_id):
    """Seed of the defence's own generator: depends on the run's seed and target only (not on the attack's stream)."""
    return (int(attack_seed or 0) * 1_000_003 + int(target_id)) % (2 ** 63 - 1)


def apply_defence(grads, kind, strength, clip=None, seed=0, device=None):
    """(defended gradient, info dict for the run record)."""
    if kind not in DEFENCES:
        raise ValueError(f"defence={kind!r} is not one of {DEFENCES} (prep Phase C F7)")
    info = {"defence": kind, "strength": strength}
    if kind == "none":
        return grads, info
    if kind == "dp_gauss":
        gen = torch.Generator(device=device if device is not None else grads[0].device)
        gen.manual_seed(seed)
        out = dp_gauss(grads, float(clip), float(strength), gen)
        info.update(clip=float(clip), noise_seed=seed)
    else:
        out = topk(grads, float(strength))
    info.update(norm_before=_total_norm(grads), norm_after=_total_norm(out))
    return out, info
