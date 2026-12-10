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


# Phase 2 (ledger B53, owner 2026-12-10): the GradViT form of the patch prior. The function above (moved verbatim, the
# golden reference; `patch_prior_form: squared`) sums SQUARED boundary differences. GradViT (Hatamizadeh et al., CVPR
# 2022, Eq. 8, Sec. 3.4.1) sums the plain l2 NORM of each boundary slice:
#   R_patch = sum_k ||x[:, :, P*k, :] - x[:, :, P*k-1, :]||_2 + sum_k ||x[:, :, :, P*k] - x[:, :, :, P*k-1]||_2
# (one norm per boundary row / column over batch, channels and the other axis). Its gradient per boundary has norm
# sqrt(2) whatever the jump size, so the term does not fade as the boundaries become smooth.
PATCH_PRIOR_FORMS = ("gradvit", "squared")


def patch_prior_loss_gradvit(x_hat, patch_size=16):
    """GradViT Eq. 8 on x_hat [N, C, H, W]: sum over patch boundaries of the l2 norm of the boundary difference."""
    N, C, H, W = x_hat.shape
    loss = x_hat.new_zeros(())
    for k in range(patch_size, H, patch_size):
        loss = loss + (x_hat[:, :, k, :] - x_hat[:, :, k - 1, :]).norm(p=2)
    for k in range(patch_size, W, patch_size):
        loss = loss + (x_hat[:, :, :, k] - x_hat[:, :, :, k - 1]).norm(p=2)
    return loss


def patch_prior(x_hat, patch_size, form="gradvit"):
    """The patch prior in the configured form (`patch_prior_form`, B53); 'squared' = the pre-B53 function, verbatim."""
    if form == "gradvit":
        return patch_prior_loss_gradvit(x_hat, patch_size=patch_size)
    if form == "squared":
        return patch_prior_loss(x_hat, patch_size=patch_size)
    raise ValueError(f"patch_prior_form={form!r} is not one of {PATCH_PRIOR_FORMS} (ledger B53)")
