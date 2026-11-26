"""Resolve run geometry from the artifacts instead of hardcoded literals (Phase-1 step 4).

Before this, the run loop hardcoded the dummy-caption shape as `(10, 384)` for CIFAR and `(20, 384)` for
everything else, and guessed the ViT patch size from substrings of `--model_name` (ledger B24, B08). Each
resolver here reads the value from the object that defines it (the victim's text position table and
embedding width, the victim's patch embedding) and compares it with the legacy rule:

  - equal (every golden run, every paper config): the inferred value is returned. It is identical to the
    legacy one, so behaviour is unchanged, and the source of truth is now the model;
  - different: the LEGACY value is returned and a WARNING names the ledger item. Phase 1 must not change a
    number; switching to the inferred value (and making the mismatch a hard gate) is the Phase-2 fix.

Pure attribute reads: no tensor op, no RNG draw.
"""
from __future__ import annotations

import logging
from typing import Any

CIFAR_TOKENS = ("CIFAR", "Cifar", "cifar")


# ── Legacy rules, copied verbatim from the pre-refactor run loop (the reference the resolvers are checked against)
def legacy_patch_size(model_name: str) -> tuple[int, bool]:
    """The old substring rule. Returns (patch_size, used_default)."""
    if "8" in model_name:
        return 8, False
    if "16" in model_name:
        return 16, False
    if "32" in model_name:
        return 32, False
    return 16, True


def legacy_txt_shape(dataset: str) -> tuple[int, int]:
    """The old dataset-name rule for the dummy caption shape `(seq_len, embed_dim)`."""
    if any(t in dataset for t in CIFAR_TOKENS):
        return (10, 384)
    return (20, 384)


# ── Model introspection
def image_patch_embed(model: Any):
    """The victim's ViT patch embedding, or None (ResNet image path, or no image modality)."""
    from FedCola.src.models.mome import ImageEmbedding
    for emb in getattr(model, "embeddings", []) or []:
        if isinstance(emb, ImageEmbedding):
            return emb.embed
    return None


def has_image_path(model: Any) -> bool:
    return any(emb is not None and getattr(emb, "modality", None) != "txt"
               for emb in getattr(model, "embeddings", []) or [])


def text_embedding(model: Any):
    """The victim's BertEmbeddings module, or None when the victim has no text modality."""
    for emb in getattr(model, "embeddings", []) or []:
        if emb is not None and hasattr(emb, "text_embeddings"):
            return emb.text_embeddings
    return None


# ── Resolvers
def resolve_patch_size(model: Any, model_name: str, logger: logging.Logger) -> int:
    legacy, used_default = legacy_patch_size(model_name)
    if used_default:
        logger.warning("Patch size not set, using default 16.")          # the legacy log line, kept
    pe = image_patch_embed(model)
    if pe is not None:
        ph, pw = pe.patch_size
        if ph != pw:
            logger.warning(f"[resolve] WARNING: non-square patches {pe.patch_size}; keeping legacy patch_size={legacy}")
            return legacy
        if ph == legacy:
            logger.info(f"[resolve] patch_size={ph} (from the victim's patch embedding; equals the legacy name rule)")
            return ph
        logger.warning(f"[resolve] WARNING: victim patch size {ph} != legacy name rule {legacy} for "
                       f"{model_name!r}; keeping {legacy} (ledger B08, Phase 2)")
        return legacy
    if has_image_path(model):
        logger.warning(f"[resolve] WARNING: {model_name!r} has no patch embedding (ResNet image path); the patch "
                       f"prior still uses the legacy name-rule patch_size={legacy} (ledger B08, Phase 2)")
    else:
        logger.info(f"[resolve] patch_size={legacy} (legacy name rule; victim has no image path, patch prior unused)")
    return legacy


def resolve_txt_shape(model: Any, seq_len: int, dataset: str, logger: logging.Logger) -> tuple[int, int]:
    """Dummy caption shape. Inferred = (seq_len, model.embed_dim); the GT caption is tokenised to
    `max_length=seq_len` and the victim's position table has `seq_len` rows, so all three must agree."""
    legacy = legacy_txt_shape(dataset)
    txt = text_embedding(model)
    if txt is None:
        logger.info(f"[resolve] txt_shape={legacy} (legacy rule; victim has no text path, shape unused)")
        return legacy
    rows = int(txt.position_embeddings.weight.shape[0])
    inferred = (int(seq_len), int(model.embed_dim))
    if inferred == legacy and rows == inferred[0]:
        logger.info(f"[gate] text-length PASSED — dummy caption {inferred} = (seq_len, embed_dim); "
                    f"position table rows = {rows}")
        return inferred
    logger.warning(f"[gate] WARNING: text-length check FAILED — legacy dummy caption shape {legacy} (from dataset "
                   f"name {dataset!r}) != (seq_len={seq_len}, embed_dim={model.embed_dim}); position table rows = "
                   f"{rows}. Keeping the legacy shape (ledger B24, Phase 2): this run attacks a caption whose "
                   "length differs from the ground truth's.")
    return legacy
