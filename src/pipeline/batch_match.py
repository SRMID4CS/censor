"""Batch > 1 (F10, X14): which reconstructed pair belongs to which ground-truth pair, and per-image metrics.

The victim's client loss is a per-pair cosine embedding loss, mean-reduced over the batch (no cross-sample term,
inversefed/data/data_processing.py), so the attack returns its B (image, caption) pairs in an arbitrary order. Each
dummy pair is optimised jointly (image j with caption j), so pairs are matched as a whole: the assignment minimises the
summed image LPIPS-VGG on [0, 1] images (Hungarian, scipy.optimize.linear_sum_assignment); the caption travels with its
image. The image is the paper's primary benchmark (main.tex l.947), hence the image cost.
"""
from __future__ import annotations

import torch


def match_to_ground_truth(output01: torch.Tensor, gt01: torch.Tensor, lpips_vgg) -> tuple[list[int], list[list[float]]]:
    """perm with output row perm[j] matched to ground truth j, and the B x B LPIPS cost (rows = outputs)."""
    from scipy.optimize import linear_sum_assignment
    n = gt01.shape[0]
    if output01.shape[0] != n:
        raise ValueError(f"batch match: {output01.shape[0]} reconstructions for {n} ground-truth images")
    cost = torch.zeros(n, n)
    with torch.no_grad():
        for r in range(n):
            cost[r] = lpips_vgg(output01[r:r + 1].expand_as(gt01), gt01, normalize=True).flatten().float().cpu()
    rows, cols = linear_sum_assignment(cost.numpy())
    perm = [0] * n
    for r, c in zip(rows.tolist(), cols.tolist()):
        perm[c] = r
    return perm, [[round(float(v), 6) for v in row] for row in cost]


def per_image_metrics(output01: torch.Tensor, gt01: torch.Tensor, target_ids, lpips_vgg, lpips_alex) -> list[dict]:
    """Per matched pair j: the image metrics of src/pipeline/image_space.image_metrics on that pair alone."""
    from src.pipeline.image_space import image_metrics
    out = []
    for j, tid in enumerate(target_ids):
        mse, psnr, ssim, lp_v, lp_a = image_metrics(output01[j:j + 1], gt01[j:j + 1], lpips_vgg, lpips_alex)
        out.append({"target_id": int(tid), "lpips_vgg": lp_v, "lpips_alex": lp_a, "psnr": float(psnr),
                    "ssim": float(ssim), "mse": mse})
    return out
