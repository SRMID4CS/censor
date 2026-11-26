"""Cross-modal CLIP terms: image-text similarity and CLIP embeddings of the current reconstruction.

Moved VERBATIM from inversefed/reconstruction_algorithms.py (tag tdsc-before-refactor-v1, 528f595) in Phase-1
step 6; that module re-exports every moved name, so legacy imports keep working. Proof: tests/attack/
test_reconstructor_split.py (each moved definition is AST-identical to the frozen copy and binds every global to
the same object as before) and the golden set (scripts/verify_refactor_equivalence.py: IDENTICAL).
"""
import numpy as np
import torch


class CrossModalMixin:
    """CLIP similarity / embeddings of (image, decoded text); mixed into GradientReconstructor."""

    def extract_text_between_tags(self, text):
        """
        Extract text between [CLS] and [SEP] tags.
        If multiple [SEP] tags exist, take the longest sequence.
        Drop everything after the final [SEP] tag.
        
        Example: "[CLS] a sea in the image . [SEP]ators rockies" -> "a sea in the image"
        """
        if not isinstance(text, str):
            return text
        
        # Check if both [CLS] and [SEP] tags exist
        if '[CLS]' not in text or '[SEP]' not in text:
            return text
        
        # Find all [SEP] positions
        sep_positions = []
        start_idx = 0
        while True:
            idx = text.find('[SEP]', start_idx)
            if idx == -1:
                break
            sep_positions.append(idx)
            start_idx = idx + 1
        
        if not sep_positions:
            return text
        
        # Find [CLS] position
        cls_idx = text.find('[CLS]')
        if cls_idx == -1:
            return text
        
        # Extract text segments between [CLS] and each [SEP]
        segments = []
        for sep_idx in sep_positions:
            segment_start = cls_idx + len('[CLS]')
            segment = text[segment_start:sep_idx].strip()
            segments.append(segment)
        
        # Return the longest segment
        longest_segment = max(segments, key=len) if segments else text
        return longest_segment

    def clip_similarity(self, image, text, device='cuda'):
        # Convert tensor to proper format for CLIP processor  
        if isinstance(image, torch.Tensor):
            # Convert from tensor to numpy array and ensure proper format
            image_np = image.detach().cpu().numpy()
            # Handle batch dimension and channel order (C,H,W) -> (H,W,C)
            if len(image_np.shape) == 4:  # Batch of images
                image_np = image_np.transpose(0, 2, 3, 1)  # (B,C,H,W) -> (B,H,W,C)
                image_np = image_np.squeeze(0)  # Remove batch dimension  
            elif len(image_np.shape) == 3:  # Single image
                image_np = image_np.transpose(1, 2, 0)  # (C,H,W) -> (H,W,C)
            
            # Ensure values are in [0, 255] range for PIL
            image_np = (image_np * 255).astype(np.uint8)
            image = image_np

        # Extract text between [CLS] and [SEP] tags
        text = self.extract_text_between_tags(text)

        inputs = self.CLIP_processor(text=text, images=image, return_tensors="pt", truncation=True, padding=True).to(device)
        outputs = self.CLIP_model(**inputs)

        cosine_similarity = torch.nn.functional.cosine_similarity(outputs.image_embeds, outputs.text_embeds, dim=-1).squeeze()
        
        return cosine_similarity

    def compute_clip_embeddings(self, image, text):
        """
        Get CLIP embeddings for image and text as per Eq. (4).
        z_i, z_t = CLIP(x_i), CLIP(x_t)
        """
        # Convert image to proper format
        if isinstance(image, torch.Tensor):
            image_np = image.detach().cpu().numpy()
            if len(image_np.shape) == 4:
                image_np = image_np.transpose(0, 2, 3, 1).squeeze(0)
            elif len(image_np.shape) == 3:
                image_np = image_np.transpose(1, 2, 0)
            image_np = (image_np * 255).astype(np.uint8)
            image = image_np
        
        # Extract text between [CLS] and [SEP] tags
        text = self.extract_text_between_tags(text)
        
        # Get embeddings
        inputs = self.CLIP_processor(text=text, images=image, return_tensors="pt", 
                                     truncation=True, padding=True).to(self.device)
        with torch.no_grad():
            outputs = self.CLIP_model(**inputs)
        
        return outputs.image_embeds, outputs.text_embeds
