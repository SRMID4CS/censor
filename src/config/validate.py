"""Startup validation of the flattened legacy config (transfer doc §3.4): fail loudly, before compute.

Deliberately narrow. The legacy reconstructors run `_validate_config`, which backfills every key in
DEFAULT_CONFIG (num_sample, KLD, steps=[], ...), so a flat config may omit those without a KeyError. This
validator therefore does NOT re-require backfilled keys (that would reject configs the code accepts). It
checks only:
  - `optim` is a known value;
  - a GAN-based / GIFD run has NON-EMPTY `steps` and `lr_io` — these backfill to `[]`, and an empty `steps`
    makes the GIFD layer loop silently run zero iterations (a wrong number that looks plausible, §0.1);
  - the Phase-2 switches, when given: `CLIP_grad_mode` is a known mode and `CLIP_text_tau` is 'auto' or > 0 (B01),
    `CLIP_lambda_txt` is 'same' or >= 0 (B37), `CLIP_confidence_schedule` / `CLIP_conf_shed_decay` are known values
    (B10), `match_reachable_only` (B11) and `image_norm_from_input` (B12) are booleans, `early_stop` is a known
    mode with theta in [0, 1], delta >= 0, integer patience / window >= 1 and boolean early_stop_img_plateau /
    early_stop_gan_txt_plateau (B38), `text_metrics` (B16) and `text_convergence` (B40) are known modes,
    `joint_shared_recon` (B04/B05) and `deterministic` (B33) are booleans (a typo would otherwise fail only inside
    the first closure, or a string 'false' would read as true).
Keys the *entry script* reads directly before the reconstructor (the B31 class: CLIP_loss, patch_prior,
init_ys, skip_model_training) are handled at compose time via the adapter's `_add_` mechanism.
"""
from __future__ import annotations

from typing import Any

from src.attack.constants import (CLIP_CONF_DECAYS, CLIP_CONF_SCHEDULES, CLIP_GRAD_MODES, EARLY_STOP_MODES,
                                  TEXT_CONVERGENCE_MODES, TEXT_METRICS_MODES)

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
    mode = flat.get("CLIP_grad_mode", "full")            # absent = full (backfilled by DEFAULT_CONFIG)
    if mode not in CLIP_GRAD_MODES:
        raise ValueError(f"CLIP_grad_mode={mode!r} is not one of {CLIP_GRAD_MODES} (ledger B01)")
    tau = flat.get("CLIP_text_tau", "auto")
    if tau != "auto" and (not isinstance(tau, (int, float)) or isinstance(tau, bool) or tau <= 0):
        raise ValueError(f"CLIP_text_tau={tau!r} must be 'auto' or a positive number (ledger B01)")
    lam_txt = flat.get("CLIP_lambda_txt", "same")
    if lam_txt != "same" and (not isinstance(lam_txt, (int, float)) or isinstance(lam_txt, bool) or lam_txt < 0):
        raise ValueError(f"CLIP_lambda_txt={lam_txt!r} must be 'same' or a number >= 0 (ledger B37)")
    sched = flat.get("CLIP_confidence_schedule", False)
    if sched not in CLIP_CONF_SCHEDULES or (sched is not False and not isinstance(sched, str)):
        raise ValueError(f"CLIP_confidence_schedule={sched!r} is not one of {CLIP_CONF_SCHEDULES} (ledger B10: "
                         "unknown modes used to fall back to global_avg silently)")
    decay = flat.get("CLIP_conf_shed_decay", "exponential")
    if decay not in CLIP_CONF_DECAYS:
        raise ValueError(f"CLIP_conf_shed_decay={decay!r} is not one of {CLIP_CONF_DECAYS} (ledger B10)")
    for key in ("joint_shared_recon", "deterministic",     # B04/B05, B33: a string 'false' would be truthy
                "norm_from_victim", "metrics_pixel_space",  # B02, B03
                "match_reachable_only",                      # B11
                "image_norm_from_input",                     # B12
                "early_stop_img_plateau", "early_stop_gan_txt_plateau",   # B38
                "cublas_workspace_pin"):                     # speed_optimizations (attack_run._apply_determinism)
        if key in flat and not isinstance(flat[key], bool):
            raise ValueError(f"{key}={flat[key]!r} must be true or false")
    es = flat.get("early_stop", "stop")                  # B38 (src/attack/early_stop.py)
    if es not in EARLY_STOP_MODES:
        raise ValueError(f"early_stop={es!r} is not one of {EARLY_STOP_MODES} (ledger B38)")
    for key, lo, hi in (("early_stop_conf_img", 0, 1), ("early_stop_conf_txt", 0, 1), ("early_stop_delta", 0, None)):
        v = flat.get(key)
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or v < lo
                              or (hi is not None and v > hi)):
            raise ValueError(f"{key}={v!r} must be a number in [{lo}, {hi if hi is not None else 'inf'}] (ledger B38)")
    for key in ("early_stop_patience", "early_stop_window"):
        v = flat.get(key)
        if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < 1):
            raise ValueError(f"{key}={v!r} must be an integer >= 1 (ledger B38)")
    for key, modes, bug in (("text_metrics", TEXT_METRICS_MODES, "B16"),
                            ("text_convergence", TEXT_CONVERGENCE_MODES, "B40")):
        if key in flat and flat[key] not in modes:
            raise ValueError(f"{key}={flat[key]!r} is not one of {modes} (ledger {bug})")
    from src.attack.priors import PATCH_PRIOR_FORMS
    if flat.get("patch_prior_form", "gradvit") not in PATCH_PRIOR_FORMS:          # B53
        raise ValueError(f"patch_prior_form={flat['patch_prior_form']!r} is not one of {PATCH_PRIOR_FORMS} (ledger B53)")
    if "patch_prior_vit_only" in flat and not isinstance(flat["patch_prior_vit_only"], bool):   # B52
        raise ValueError(f"patch_prior_vit_only={flat['patch_prior_vit_only']!r} must be true or false (ledger B52)")
    _validate_phase_c(flat)
    return flat


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _validate_phase_c(flat: dict[str, Any]) -> None:
    """prep_experiments Phase C keys (F1, F2, F3, F7); absent keys take their DEFAULT_CONFIG / run-loop defaults."""
    from src.attack.constants import CLIP_SCHEDULES, CLIP_TXT_GATES, DEFENCES
    from src.attack.schedules import NEEDS_CONF
    cs = flat.get("clip_schedule", "legacy")
    if cs not in CLIP_SCHEDULES:
        raise ValueError(f"clip_schedule={cs!r} is not one of {CLIP_SCHEDULES} (F2)")
    if cs in NEEDS_CONF and flat.get("CLIP_confidence_loss", -1) > 0 and not flat.get("CLIP_confidence_schedule"):
        raise ValueError(f"clip_schedule={cs} needs a confidence mode in CLIP_confidence_schedule (F2)")
    gate = flat.get("clip_txt_gate", "none")   # owner 2026-12-18 (B37 / X02)
    if gate not in CLIP_TXT_GATES:
        raise ValueError(f"clip_txt_gate={gate!r} is not one of {CLIP_TXT_GATES}")
    th = flat.get("clip_warmup_theta", 0.9)
    if not _num(th) or not 0 <= th < 1:
        raise ValueError(f"clip_warmup_theta={th!r} must be in [0, 1) (F2)")
    for key in ("clip_warmup_rho", "img_match_weight"):
        v = flat.get(key, 0)
        if not _num(v) or v < 0:
            raise ValueError(f"{key}={v!r} must be a number >= 0 (F2 / F3)")
    for key in ("trace_every", "trace_eval_every"):
        v = flat.get(key, 0)
        if not isinstance(v, int) or isinstance(v, bool) or v < 0:
            raise ValueError(f"{key}={v!r} must be an integer >= 0 (F1)")
    if "true_gradient_only" in flat and not isinstance(flat["true_gradient_only"], bool):
        raise ValueError(f"true_gradient_only={flat['true_gradient_only']!r} must be true or false (F7)")
    for key in ("fast_closure", "clip_cache", "ys_screen"):   # lean closure; speed Phase 2; BigGAN class
        if key in flat and not isinstance(flat[key], bool):
            raise ValueError(f"{key}={flat[key]!r} must be true or false")
    # BigGAN class (src/attack/class_init.py)
    p = flat.get("ys_screen_prob", 0.5)
    if not _num(p) or not 0 < p < 1:
        raise ValueError(f"ys_screen_prob={p!r} must be a number in (0, 1)")
    v = flat.get("ys_lr", 0.0)
    if not _num(v) or v < 0:
        raise ValueError(f"ys_lr={v!r} must be a number >= 0 (0 = one Adam group with z)")
    v = flat.get("ys_tau_end", 1.0)
    if not _num(v) or not 0 < v <= 1:
        raise ValueError(f"ys_tau_end={v!r} must be a number in (0, 1]")
    if (flat.get("generative_model") == "BigGAN" and flat.get("init_ys") != "optim"
            and (flat.get("ys_screen") or flat.get("ys_lr", 0.0) > 0 or flat.get("ys_tau_end", 1.0) != 1.0)):
        raise ValueError(f"ys_screen / ys_lr / ys_tau_end act on init_ys=optim only (init_ys={flat.get('init_ys')!r})")
    d, s = flat.get("defence", "none"), flat.get("defence_strength", 0)
    if d not in DEFENCES:
        raise ValueError(f"defence={d!r} is not one of {DEFENCES} (F7)")
    if d != "none" and flat.get("defense_method") not in (None, "None", [], ""):
        raise ValueError(f"defence={d!r} and the legacy defense_method={flat['defense_method']!r}: use one (F7)")
    if d == "dp_gauss":
        c = flat.get("defence_clip")
        if not _num(s) or s < 0:
            raise ValueError(f"dp_gauss: defence_strength (z) = {s!r} must be >= 0 (F7)")
        if not _num(c) or c <= 0:
            raise ValueError(f"dp_gauss: defence_clip (C) = {c!r} must be a number > 0 (F7)")
    if d == "topk" and (not _num(s) or not 0 < s <= 100):
        raise ValueError(f"topk: defence_strength (p, % kept) = {s!r} must be in (0, 100] (F7)")
