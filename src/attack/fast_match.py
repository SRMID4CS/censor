"""Lean gradient matching for the closure (`fast_closure`, owner 2026-12-11; docs/reviews/batched_restarts_FEASIBILITY.md).

The same math as `reconstruction_costs(cost_fn='sim_cmpr0')`, `compute_confidence` and `compute_quality` on one call,
with the per-step overhead removed:
  - gradients only for the parameters the closure reads (`plan.need`), none zero-filled;
  - one concatenation + one dot product per parameter set instead of a Python loop over parameters;
  - the target side (flat true gradient, its norms) computed once per target and cached;
  - no `topk` mask: at compression ratio 0 the `sim_cmpr0` mask keeps every element (|t| >= min|t|), so it is the
    plain cosine `sim`;
  - no `torch.cuda.empty_cache()` per step.
Only the float summation order differs from the legacy functions (tests/attack/test_fast_closure.py: equal to 1e-10
in float64). Unsupported settings (another cost_fn, 'linear' / 'exp' weights, a legacy `defense_method`, a subset
spec the legacy cost resolves randomly or by norm) fall back to the legacy closure body.

A parameter the dummy input cannot reach has no gradient: it contributes 0 to the trial side, and its target entry
(zero under B11 `match_reachable_only`, the true value otherwise) still counts in the target norm, as before.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from inversefed.indices_fedcola import select_indices_fedcola

# subset strings the legacy `reconstruction_costs` resolves deterministically (src/attack/costs.py)
_FEDCOLA_KEYS = (("img_emb", "img_embedding"), ("txt_emb", "txt_embedding"), ("img_block", "img_blocks"),
                 ("txt_block", "txt_blocks"), ("head", "heads"))


def resolve_cost_indices(indices, model, n_params):
    """The parameter indices `reconstruction_costs` matches for `indices`, or None when the fast path does not
    support the spec (random 'batch', norm-ranked 'top*', ...). Same mapping as src/attack/costs.py."""
    if isinstance(indices, (list, tuple)):
        return sorted(int(i) for i in indices)
    if indices == "def":
        return list(range(n_params))
    if isinstance(indices, str) and indices.startswith("fedcola") and model is not None:
        return select_indices_fedcola(model, select=[k for s, k in _FEDCOLA_KEYS if s in indices])
    return None


def fast_supported(config, indices, model, n_params):
    """Why the fast path cannot run this closure ('' = it can)."""
    if config.get("cost_fn") != "sim_cmpr0":
        return f"cost_fn={config.get('cost_fn')!r} (fast path: sim_cmpr0 only)"
    if config.get("weights") in ("linear", "exp"):
        return f"weights={config.get('weights')!r}"
    if config.get("defense_method") not in (None, "None", [], ""):   # as src/config/validate.py: no legacy defence
        return f"legacy defense_method={config.get('defense_method')!r}"
    if resolve_cost_indices(indices, model, n_params) is None:
        return f"indices={indices!r}"
    return ""


@dataclass
class Plan:
    """What one closure (a given subset spec) needs: the matched subset, the C_m / Q_m sets, their union."""
    sub: list
    img_all: list
    txt_all: list
    need: list
    params: list = field(repr=False)


def make_plan(model, indices, with_modality_sets):
    params = list(model.parameters())
    sub = resolve_cost_indices(indices, model, len(params))
    img_all = select_indices_fedcola(model, select=["img_embedding", "img_blocks"])
    txt_all = select_indices_fedcola(model, select=["txt_embedding", "txt_blocks"])
    need = set(sub)
    if with_modality_sets:
        need |= set(img_all) | set(txt_all)
    return Plan(sub=sub, img_all=img_all, txt_all=txt_all, need=sorted(need), params=params)


class TargetCache:
    """Per (target list, parameter set, reachability) constants: the flat target over the reachable parameters (for
    the dot product), its squared norm over ALL parameters of the set, and over the unreachable ones (Q_m)."""

    def __init__(self):
        self._target = None
        self._store = {}

    def get(self, target, idx, reach):
        if target is not self._target:                       # a new target: drop the old constants
            self._target, self._store = target, {}
        key = (tuple(idx), reach)
        hit = self._store.get(key)
        if hit is None:
            r = [k for k, ok in zip(idx, reach) if ok]
            u = [k for k, ok in zip(idx, reach) if not ok]
            flat = torch.cat([target[k].reshape(-1) for k in r]) if r else target[idx[0]].new_zeros(0)
            n_all = sum((target[k].pow(2).sum() for k in idx), target[idx[0]].new_zeros(()))
            n_unr = sum((target[k].pow(2).sum() for k in u), target[idx[0]].new_zeros(()))
            hit = (flat.detach(), n_all.detach(), n_unr.detach())
            self._store[key] = hit
        return hit


def _trial_flat(grads, idx):
    """(flat trial gradient over the reachable parameters of `idx`, reachability flags)."""
    reach = tuple(grads[k] is not None for k in idx)
    parts = [grads[k].reshape(-1) for k, ok in zip(idx, reach) if ok]
    return (torch.cat(parts) if parts else None), reach


def sim_cost(grads, target, idx, cache):
    """`reconstruction_costs([g], target, 'sim_cmpr0', idx, weights='equal')` = 1 - <g, t> / (||g|| ||t||)."""
    G, reach = _trial_flat(grads, idx)
    T, n_t, _ = cache.get(target, idx, reach)
    if G is None:
        return 1 + T.new_zeros(()) / T.new_zeros(()).sqrt() / n_t.sqrt()   # legacy: 0/0 -> nan, kept
    return 1 - torch.dot(G, T) / G.pow(2).sum().sqrt() / n_t.sqrt()


def confidence(grads, target, idx, cache):
    """`compute_confidence`: clamp(<g, t> / (||g|| ||t||), 0, 1); 0 when either norm < 1e-10."""
    G, reach = _trial_flat(grads, idx)
    T, n_t, _ = cache.get(target, idx, reach)
    device = n_t.device
    if G is None:
        return torch.tensor(0.0, device=device)
    g_norm, t_norm = G.pow(2).sum().sqrt(), n_t.sqrt()
    if g_norm < 1e-10 or t_norm < 1e-10:
        return torch.tensor(0.0, device=device)
    return torch.clamp(torch.dot(G, T) / (g_norm * t_norm), 0.0, 1.0)


def quality(grads, target, idx, cache):
    """`compute_quality`: clamp(1 - ||g - t|| / ||t||, 0, 1); 0 when ||t|| < 1e-10."""
    G, reach = _trial_flat(grads, idx)
    T, n_t, n_unr = cache.get(target, idx, reach)
    device = n_t.device
    diff2 = n_unr + ((G - T).pow(2).sum() if G is not None else 0.0)
    t_norm = n_t.sqrt()
    if t_norm < 1e-10:
        return torch.tensor(0.0, device=device)
    return torch.clamp(1.0 - diff2.sqrt() / t_norm, 0.0, 1.0)
