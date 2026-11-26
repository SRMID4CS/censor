"""MMGIA quality weights and CWSF modality confidences (gradient-agreement scores) and their fusion.

Moved VERBATIM from inversefed/reconstruction_algorithms.py (tag tdsc-before-refactor-v1, 528f595) in Phase-1
step 6; that module re-exports every moved name, so legacy imports keep working. Proof: tests/attack/
test_reconstructor_split.py (each moved definition is AST-identical to the frozen copy and binds every global to
the same object as before) and the golden set (scripts/verify_refactor_equivalence.py: IDENTICAL).
"""
import torch


class ConfidenceFusionMixin:
    """Q(x_m) (MMGIA), C_m (CWSF) and the fused embedding; mixed into GradientReconstructor."""

    def compute_quality(self, trial_gradient, input_gradient, indices):
        """
        Compute quality parameter Q(x_m) using L2-based metric
        Q(x_m) = 1 - ||∇W' - ∇W|| / ||∇W||
        """
        # Initialize as tensors with proper device
        device = input_gradient[0].device
        gradient_diff_norm = torch.tensor(0.0, device=device)
        input_gradient_norm = torch.tensor(0.0, device=device)
        
        for i in indices:
            gradient_diff_norm += (trial_gradient[i] - input_gradient[i]).pow(2).sum()
            input_gradient_norm += input_gradient[i].pow(2).sum()
        
        gradient_diff_norm = gradient_diff_norm.sqrt()
        input_gradient_norm = input_gradient_norm.sqrt()
        
        # Avoid division by zero
        if input_gradient_norm < 1e-10:
            return torch.tensor(0.0, device=device)
        
        quality = 1.0 - (gradient_diff_norm / input_gradient_norm)
        return torch.clamp(quality, 0.0, 1.0)  # Ensure Q in [0,1]

    def compute_confidence(self, trial_gradient, input_gradient, indices):
        """
        Compute modality confidence score C_m using cosine similarity of gradients.
        C_m = max(0, <∇W', ∇W> / (||∇W'|| * ||∇W||))
        
        This is mathematically sound as it's naturally bounded in [0,1] and represents
        how well the dummy gradient's direction aligns with the true gradient.
        """
        device = input_gradient[0].device
        
        # Compute dot product and norms
        dot_product = torch.tensor(0.0, device=device)
        trial_norm = torch.tensor(0.0, device=device)
        input_norm = torch.tensor(0.0, device=device)
        
        for i in indices:
            # Flatten gradients for dot product
            trial_flat = trial_gradient[i].flatten()
            input_flat = input_gradient[i].flatten()
            
            dot_product += torch.dot(trial_flat, input_flat)
            trial_norm += trial_flat.pow(2).sum()
            input_norm += input_flat.pow(2).sum()
        
        trial_norm = trial_norm.sqrt()
        input_norm = input_norm.sqrt()
        
        # Avoid division by zero
        if trial_norm < 1e-10 or input_norm < 1e-10:
            return torch.tensor(0.0, device=device)
        
        # Cosine similarity
        confidence = dot_product / (trial_norm * input_norm)
        
        # Ensure confidence is in [0, 1]
        return torch.clamp(confidence, 0.0, 1.0)

    def compute_fused_embedding(self, img_embed, txt_embed, w_img, w_txt):
        """
        Compute fused embedding as per Eq. (5) from paper.
        z_fused = Σ_m w_m * z_m
        """
        z_fused = w_img * img_embed + w_txt * txt_embed
        return z_fused
