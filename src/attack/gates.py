"""Preflight gates: assert, before the attack runs, the claims its result rests on (transfer doc §5).

Every gate here PASSES on every committed config and every golden run (checked 2026-11-26), as Phase 1
requires; a config that fails one would otherwise produce a wrong number that looks plausible:

  batch-size-1         num_images == 1 whenever the CLIP terms or BigGAN are used (ledger B22: those code
                       paths index with the batch index, squeeze the batch, and build (1, 1000) class vectors),
                       EXCEPT on the path built for a batch (F10, X14): the joint reconstructor on the multimodal
                       client with CLIP_grad_mode full / image (per-pair CLIP terms, src/attack/closure.py), one
                       BigGAN class row per image (src/attack/class_init.py) and GT matching in the run loop
                       (src/pipeline/batch_match.py); no unrelated pairs, no ground-truth text init
  subset-non-empty     every `fedcola_*` gradient subset the run uses selects >= 1 parameter (an empty subset
                       makes the cosine cost divide by a zero norm -> NaN, silently)
  generator-geometry   BigGAN's z_dim / num_classes equal the values hardcoded in the reconstructor (128 /
                       1000), end_layer equals the generator depth, and each per-layer GIFD list (steps, lr_io,
                       max_radius_*) has one entry per searched layer
  victim-input-size    the ground-truth image matches the ViT patch embedding's input size

ValueError = invalid configuration; RuntimeError = violated runtime claim. Pure reads, no RNG.
"""
from __future__ import annotations

import logging
from typing import Any

from inversefed.indices_fedcola import select_indices_fedcola

# Since step 6h the reconstructor reads z_dim / num_classes from G.config (src/attack/gifd.py: init_dummy_z /
# init_var); the gate checks they exist and are positive ints instead of pinning 128 / 1000.
PER_LAYER_KEYS = ("steps", "lr_io", "max_radius_gen_out", "max_radius_noises", "max_radius_latent")


def _clip_terms_on(config: dict[str, Any]) -> list[str]:
    return [k for k in ("CLIP_loss", "CLIP_fused_loss", "CLIP_confidence_loss")
            if isinstance(config.get(k), (int, float)) and config.get(k) > 0]


def batch_unsupported(config: dict[str, Any], variant: str | None) -> list[str]:
    """Why a batch > 1 cannot run on this config (empty list = the F10 batch path covers it)."""
    why = []
    if variant != "joint" or config.get("optim") != "joint":
        why.append(f"variant={variant!r} optim={config.get('optim')!r} (only the joint reconstructor has the batch path)")
    if config.get("model") != "FedCola_IMG_TXT":
        why.append(f"model={config.get('model')!r} (only the multimodal client)")
    if _clip_terms_on(config) and config.get("CLIP_grad_mode", "full") == "legacy":
        why.append("CLIP_grad_mode=legacy (the legacy CLIP path squeezes the batch)")
    if config.get("init_text") == "ground_truth":
        why.append("init_text=ground_truth")
    off = config.get("unrelated_target_offset", -1)
    if off is not None and off > 0:
        why.append(f"unrelated_target_offset={off} (unrelated pairs are built for one pair only)")
    if config.get("generative_model") not in ("BigGAN", "", None):
        why.append(f"generative_model={config.get('generative_model')!r}")
    return why


def assert_batch_size_one(config: dict[str, Any], logger: logging.Logger, variant: str | None = None) -> None:
    n = config.get("num_images")
    clip = _clip_terms_on(config)
    gan = config.get("generative_model") == "BigGAN"
    if n != 1 and (clip or gan) and isinstance(n, int) and n > 1 and not batch_unsupported(config, variant):
        logger.info(f"[gate] batch-size-1 PASSED (batch path, F10) — num_images={n}; CLIP terms on: {clip or 'none'}; "
                    f"BigGAN: {gan}; per-pair CLIP, one class row per image, GT matching by LPIPS")
        return
    if n != 1 and (clip or gan):
        why = batch_unsupported(config, variant) if isinstance(n, int) and n > 1 else [f"num_images={n!r}"]
        raise ValueError(
            f"BATCH-SIZE-1 GATE FAILED — num_images={n} with {clip + (['BigGAN'] if gan else [])}. The CLIP terms and "
            "the BigGAN class vector only support one sample per gradient (ledger B22); results would be silently "
            f"wrong. Set num_images: 1. Not covered by the batch path (F10): {'; '.join(why)}.")
    logger.info(f"[gate] batch-size-1 PASSED — num_images={n}; CLIP terms on: {clip or 'none'}; BigGAN: {gan}")


def _groups_for(indices: str) -> list[str]:
    """The exact string -> group mapping of reconstruction_costs (reconstruction_algorithms.py)."""
    groups = []
    if "img_emb" in indices:
        groups.append("img_embedding")
    if "txt_emb" in indices:
        groups.append("txt_embedding")
    if "img_block" in indices:
        groups.append("img_blocks")
    if "txt_block" in indices:
        groups.append("txt_blocks")
    if "head" in indices:
        groups.append("heads")
    return groups


def assert_subsets_nonempty(model: Any, config: dict[str, Any], variant: str, logger: logging.Logger) -> None:
    keys = ("img_indices", "txt_indices") if variant == "joint" and config.get("optim") == "joint" else ("indices",)
    evidence = []
    for key in keys:
        spec = config.get(key)
        if not isinstance(spec, str) or not spec.startswith("fedcola"):
            evidence.append(f"{key}={spec!r} (not a fedcola subset)")
            continue
        selected = select_indices_fedcola(model, select=_groups_for(spec))
        if not selected:
            raise RuntimeError(
                f"SUBSET-NON-EMPTY GATE FAILED — {key}={spec!r} selects 0 parameters of {type(model).__name__} "
                f"(groups {_groups_for(spec)}; full-ResNet victims have no image blocks). The cosine cost would divide "
                "by a zero norm and return NaN. Choose a subset that exists for this victim.")
        evidence.append(f"{key}={spec} -> {len(selected)} tensors")
    logger.info(f"[gate] subset-non-empty PASSED — {'; '.join(evidence)}")


def assert_generator_geometry(G: Any, config: dict[str, Any], logger: logging.Logger) -> None:
    if config.get("generative_model") != "BigGAN" or G is None:
        return
    n_layers = len(G.generator.layers)
    z_dim, n_cls = G.config.z_dim, G.config.num_classes
    problems = []
    for name, value in (("z_dim", z_dim), ("num_classes", n_cls)):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            problems.append(f"G.config.{name}={value!r} is not a positive int (the latent / class vector size)")
    if config.get("end_layer") != n_layers:
        problems.append(f"end_layer={config.get('end_layer')} but the generator has {n_layers} layers")
    if config.get("gifd"):
        searched = n_layers - int(config.get("start_layer", 0))
        for key in PER_LAYER_KEYS:
            if key in config and len(config[key]) != searched:
                problems.append(f"len({key})={len(config[key])} != searched layers {searched}")
    if problems:
        raise RuntimeError("GENERATOR-GEOMETRY GATE FAILED — " + "; ".join(problems) +
                           ". GIFD would index past a list or skip layers silently. Fix the config to match the "
                           "generator (len(G.generator.layers) layers).")
    logger.info(f"[gate] generator-geometry PASSED — BigGAN z_dim={z_dim}, classes={n_cls}, layers={n_layers}, "
                f"per-layer lists of length {n_layers - int(config.get('start_layer', 0))}")


def assert_victim_input_size(model: Any, img_shape: tuple, logger: logging.Logger) -> None:
    from src.models.resolve import image_patch_embed
    pe = image_patch_embed(model)
    if pe is None or len(img_shape) != 3:
        return
    if tuple(img_shape[1:]) != tuple(pe.img_size):
        raise RuntimeError(f"VICTIM-INPUT-SIZE GATE FAILED — ground truth {tuple(img_shape[1:])} vs the patch "
                           f"embedding's {tuple(pe.img_size)}. Set --resize to the victim's image size.")
    logger.info(f"[gate] victim-input-size PASSED — {tuple(img_shape[1:])} = patch embedding input size")
