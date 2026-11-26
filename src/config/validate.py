"""Startup validation of the flattened legacy config (transfer doc §3.4): fail loudly, before compute.

Deliberately narrow. The legacy reconstructors run `_validate_config`, which backfills every key in
DEFAULT_CONFIG (num_sample, KLD, steps=[], ...), so a flat config may omit those without a KeyError. This
validator therefore does NOT re-require backfilled keys (that would reject configs the code accepts). It
checks only:
  - `optim` is a known value;
  - a GAN-based / GIFD run has NON-EMPTY `steps` and `lr_io` — these backfill to `[]`, and an empty `steps`
    makes the GIFD layer loop silently run zero iterations (a wrong number that looks plausible, §0.1).
Keys the *entry script* reads directly before the reconstructor (the B31 class: CLIP_loss, patch_prior,
init_ys, skip_model_training) are handled at compose time via the adapter's `_add_` mechanism.
"""
from __future__ import annotations

from typing import Any

_KNOWN_OPTIM = {"joint", "GAN_based", "GAN_free"}


def _is_gan_based(flat: dict[str, Any]) -> bool:
    return bool(flat.get("gifd")) or flat.get("optim") == "GAN_based" or flat.get("img_recon_method") == "GAN_based"


def validate_legacy_cfg(flat: dict[str, Any]) -> dict[str, Any]:
    """Raise ValueError on a config that would run wrong; else return it unchanged."""
    optim = flat.get("optim")
    if optim not in _KNOWN_OPTIM:
        raise ValueError(f"optim={optim!r} is not one of {sorted(_KNOWN_OPTIM)}")
    if _is_gan_based(flat):
        for key in ("steps", "lr_io"):
            val = flat.get(key)
            if not val:
                raise ValueError(f"GAN-based run needs a non-empty {key!r} (got {val!r}); an empty {key} makes "
                                 "the GIFD layer loop run zero iterations and silently returns the init")
    return flat
