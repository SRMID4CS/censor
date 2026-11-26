"""Image priors used by the gradient closure (GradViT patch prior; TV stays in inversefed.metrics).

Moved VERBATIM from inversefed/reconstruction_algorithms.py (tag tdsc-before-refactor-v1, 528f595) in Phase-1
step 6; that module re-exports every moved name, so legacy imports keep working. Proof: tests/attack/
test_reconstructor_split.py (each moved definition is AST-identical to the frozen copy and binds every global to
the same object as before) and the golden set (scripts/verify_refactor_equivalence.py: IDENTICAL).
"""
import torch


def patch_prior_loss(x_hat, patch_size=16):
    """
    Patch prior (GradViT): penalize discontinuities at patch boundaries.
    Uses squared L2 across channels at each boundary pixel.
    x_hat: [N, C, H, W]
    """
    N, C, H, W = x_hat.shape
    device = x_hat.device

    loss = x_hat.new_zeros(())
    # Horizontal boundaries (rows at k*patch_size)
    if H >= patch_size:
        h_idx = torch.arange(patch_size, H, patch_size, device=device)
        dh = x_hat[:, :, h_idx, :] - x_hat[:, :, h_idx - 1, :]
        loss = loss + dh.pow(2).sum()

    # Vertical boundaries (cols at k*patch_size)
    if W >= patch_size:
        w_idx = torch.arange(patch_size, W, patch_size, device=device)
        dv = x_hat[:, :, :, w_idx] - x_hat[:, :, :, w_idx - 1]
        loss = loss + dv.pow(2).sum()

    return loss
