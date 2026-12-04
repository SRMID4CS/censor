"""The attack's image space (Phase 2, ledger B02 / B03).

B02: the attack denormalises with `dm, ds` (clamp bounds, saved PNGs, CLIP input, PSNR). Before Phase 2 these came from
`inversefed.consts.<dataset>_mean/_std`, which hold ImageNet stats for COCO / Flickr30k although the victim's loader
normalises those with 0.5 / 0.5 (`--imnorm`, `inversefed/data/data_processing.py:_get_transform`). `victim_norm_stats`
reads the stats from the `Normalize` inside the target dataset's own transform instead, so the attack always
denormalises exactly as the victim normalised.

B03: SSIM's constants (C1 = 0.01², C2 = 0.03²) assume data range 1 and LPIPS expects [-1, 1]; both used to get the
victim-normalised tensors. `image_metrics` computes PSNR / MSE / SSIM / LPIPS all on the denormalised [0, 1] images
(LPIPS with normalize=True, i.e. its own [0, 1] -> [-1, 1] mapping).
"""
from __future__ import annotations

import torch
import torchvision


def _find_normalize(transform):
    """The first torchvision Normalize inside `transform` (Compose trees included), else None."""
    if isinstance(transform, torchvision.transforms.Normalize):
        return transform
    for sub in getattr(transform, "transforms", None) or []:
        found = _find_normalize(sub)
        if found is not None:
            return found
    return None


def victim_norm_stats(dataset):
    """(mean, std, where) of the image normalisation the dataset applies; walks `.dataset` wrappers (Subset, ...).

    A dataset with an image transform but no Normalize -> identity (0, 1). No transform anywhere -> None (caller
    falls back to the consts)."""
    seen, node, saw_transform = set(), dataset, False
    while node is not None and id(node) not in seen:
        seen.add(id(node))
        transform = getattr(node, "transform", None)
        if transform is not None:
            saw_transform = True
            norm = _find_normalize(transform)
            if norm is not None:
                return list(map(float, norm.mean)), list(map(float, norm.std)), type(node).__name__ + ".transform"
        node = getattr(node, "dataset", None)
    if saw_transform:
        return [0.0], [1.0], "transform without Normalize (identity)"
    return None


def image_metrics(output_den, ground_truth_den, lpips_vgg, lpips_alex):
    """MSE, PSNR, SSIM, LPIPS(vgg), LPIPS(alex) of [0, 1] images (B03: one space for every metric)."""
    from inversefed import metrics
    mse = (output_den - ground_truth_den).pow(2).mean().item()
    psnr = metrics.psnr(output_den, ground_truth_den, factor=1)
    ssim, _ = metrics.ssim_batch(output_den, ground_truth_den)
    with torch.no_grad():
        lp_v = lpips_vgg(output_den, ground_truth_den, normalize=True).squeeze().mean().item()
        lp_a = lpips_alex(output_den, ground_truth_den, normalize=True).squeeze().mean().item()
    return mse, psnr, ssim, lp_v, lp_a
