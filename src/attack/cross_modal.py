"""Cross-modal CLIP terms: image-text similarity and CLIP embeddings of the current reconstruction.

Moved VERBATIM from inversefed/reconstruction_algorithms.py (tag tdsc-before-refactor-v1, 528f595) in Phase-1
step 6; that module re-exports every moved name, so legacy imports keep working. Proof: tests/attack/
test_reconstructor_split.py (each moved definition is AST-identical to the frozen copy and binds every global to
the same object as before) and the golden set (scripts/verify_refactor_equivalence.py: IDENTICAL).

Phase 2 (B01): `clip_pixel_values` / `clip_embeddings` (module functions, below the class) are the differentiable
image branch used when `CLIP_grad_mode != 'legacy'`; the class methods are unchanged and serve `legacy`.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F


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


def clip_pixel_values(image01, image_processor):
    """Differentiable torch copy of CLIPImageProcessor for an image tensor already in [0, 1], shape (B,)3,H,W.

    B01: the processor path (`.detach().cpu().numpy()` -> uint8 -> PIL) cuts the autograd graph. Same steps here:
    resize the shortest edge (bicubic, antialiased; skipped when it already matches, as PIL does), centre crop,
    normalise with the processor's own mean / std (read from the processor, not hardcoded). `do_rescale` (x/255 on
    uint8) is the identity for an image already in [0, 1]. Options this port does not cover raise.
    """
    ip = image_processor
    x = image01.unsqueeze(0) if image01.dim() == 3 else image01
    if ip.do_resize:
        if set(ip.size) != {"shortest_edge"} or ip.resample != 3:      # 3 = PIL.Image.BICUBIC
            raise NotImplementedError(f"CLIP resize size={ip.size} resample={ip.resample}: only shortest_edge + bicubic is ported")
        h, w = x.shape[-2:]
        short = ip.size["shortest_edge"]
        if min(h, w) != short:                                          # transformers get_resize_output_image_size
            nh, nw = (short, int(short * w / h)) if h <= w else (int(short * h / w), short)
            x = F.interpolate(x, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True)
    if ip.do_center_crop:
        ch, cw = ip.crop_size["height"], ip.crop_size["width"]
        h, w = x.shape[-2:]
        top, left = (h - ch) // 2, (w - cw) // 2
        x = x[..., top:top + ch, left:left + cw]
    if ip.do_rescale and not math.isclose(ip.rescale_factor, 1 / 255):
        raise NotImplementedError(f"CLIP rescale_factor={ip.rescale_factor}: the port assumes 1/255 (uint8 -> [0, 1])")
    if ip.do_normalize:
        mean = torch.tensor(ip.image_mean, dtype=x.dtype, device=x.device).view(1, -1, 1, 1)
        std = torch.tensor(ip.image_std, dtype=x.dtype, device=x.device).view(1, -1, 1, 1)
        x = (x - mean) / std
    return x


def clip_embeddings(clip_model, clip_processor, image01, text, device):
    """Unit-norm CLIP (image, text) embeddings, as CLIPModel.forward returns them (`image_embeds`, `text_embeds`).

    The image branch keeps the autograd graph of `image01` (B01). The text is a decoded string, so its embedding is
    a constant: no gradient can reach the reconstructed text through CLIP (argmax decode, different tokenizer).
    """
    z_img = clip_model.get_image_features(pixel_values=clip_pixel_values(image01.to(device), clip_processor.image_processor))
    with torch.no_grad():
        tokens = clip_processor.tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(device)
        z_txt = clip_model.get_text_features(**tokens)
    return z_img / z_img.norm(p=2, dim=-1, keepdim=True), z_txt / z_txt.norm(p=2, dim=-1, keepdim=True)


def clip_image_embedding(clip_model, clip_processor, image01, device):
    """Unit-norm CLIP image embedding; keeps the autograd graph of `image01`."""
    z = clip_model.get_image_features(pixel_values=clip_pixel_values(image01.to(device), clip_processor.image_processor))
    return z / z.norm(p=2, dim=-1, keepdim=True)


@torch.no_grad()
def clip_text_embedding(clip_model, clip_processor, text, device):
    """Unit-norm CLIP text embedding of a string (a constant)."""
    tokens = clip_processor.tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(device)
    z = clip_model.get_text_features(**tokens)
    return z / z.norm(p=2, dim=-1, keepdim=True)


def clip_text_features_from_token_embeds(clip_model, token_embeds):
    """CLIPModel.get_text_features for a sequence given as token EMBEDDINGS (B, L, width) instead of ids.

    Same computation as transformers' CLIPTextTransformer.forward (position embeddings, causal mask, encoder, final
    layer norm, pooling at the end-of-text token, text projection) — the end-of-text token must be the LAST position
    (no padding). Exact for one-hot inputs: tests/attack/test_clip_grad.py.
    """
    from transformers.modeling_attn_mask_utils import _create_4d_causal_attention_mask
    tm = clip_model.text_model
    hidden = tm.embeddings(inputs_embeds=token_embeds)
    causal = _create_4d_causal_attention_mask(hidden.shape[:2], hidden.dtype, device=hidden.device)
    out = tm.encoder(inputs_embeds=hidden, attention_mask=None, causal_attention_mask=causal)
    last = tm.final_layer_norm(out.last_hidden_state)
    return clip_model.text_projection(last[:, -1])


_VOCAB_BRIDGE = {}


def victim_to_clip_vocab_bridge(clip_model, clip_processor, victim_tokenizer, device):
    """Map every token of the victim's (BERT word-piece) vocabulary to CLIP's token-embedding space.

    Returns (E_map [V_victim, width], allowed [V_victim] bool). Row v = the mean CLIP token embedding of the BPE pieces
    of token v's string ('##' continuation marks stripped). Special / unused tokens are not allowed in the soft
    distribution. Built once per (CLIP model, tokenizer) and cached; an approximation used ONLY for the gradient.
    """
    key = (id(clip_model), id(victim_tokenizer), str(device))
    if key in _VOCAB_BRIDGE:
        return _VOCAB_BRIDGE[key]
    vocab = victim_tokenizer.convert_ids_to_tokens(list(range(len(victim_tokenizer))))
    special = set(victim_tokenizer.all_special_tokens)
    words = [t[2:] if t.startswith("##") else t for t in vocab]
    allowed = torch.tensor([(t not in special) and not (t.startswith("[") and t.endswith("]")) and len(w) > 0
                            for t, w in zip(vocab, words)], dtype=torch.bool)
    pieces = clip_processor.tokenizer(words, add_special_tokens=False)["input_ids"]
    table = clip_model.text_model.embeddings.token_embedding.weight.detach()
    width = table.shape[1]
    E_map = torch.zeros(len(vocab), width, dtype=table.dtype, device=table.device)
    for v, ids in enumerate(pieces):
        if ids and allowed[v]:
            E_map[v] = table[ids].mean(dim=0)
        else:
            allowed[v] = False
    _VOCAB_BRIDGE[key] = (E_map.to(device), allowed.to(device))
    return _VOCAB_BRIDGE[key]


def resolve_text_tau(tau, embed_dim):
    """`CLIP_text_tau`: a positive number, or 'auto' = 1/sqrt(embed_dim) — the std of the cosine between random
    directions in the victim's embedding space, so competitor logits cos/tau have unit spread. Measured (2026-12-04,
    random 30522x384 table, 5 captions): tau 0.05 (= auto at d=384) keeps the surrogate at cos 0.93 to the exact CLIP
    embedding and gives a gradient while the caption is uncertain; tau >= 0.1 drops fidelity to 0.36-0.8."""
    if tau == "auto":
        return 1.0 / math.sqrt(embed_dim)
    return float(tau)


def clip_text_embedding_st(clip_model, clip_processor, text, text_embeds, victim_word_embeddings, victim_tokenizer,
                           tau, device, z_exact=None):
    """Unit-norm CLIP text embedding of the decoded caption with a STRAIGHT-THROUGH gradient to the dummy caption.

    Forward value = the exact CLIP embedding of `text` (the decoded string, as `clip_text_embedding`). Gradient = that of
    a soft surrogate: each content position j of the dummy caption `text_embeds` [L, d] becomes the CLIP token embedding
    sum_v p_jv E_map[v], with p_j = softmax(cos(text_embeds_j, victim_word_embeddings) / tau) over the victim's vocabulary
    (the decode is the argmax of the same cosine), between CLIP's start / end tokens; content = the positions between the
    first [CLS] and the last [SEP] of the argmax decode, special tokens dropped. B01: CLIP acting on the text modality.
    `z_exact`: the forward value if the caller already has it (`clip_cache`; = clip_text_embedding(text)).
    """
    if z_exact is None:
        z_exact = clip_text_embedding(clip_model, clip_processor, text, device)
    z_soft = clip_text_surrogate(clip_model, clip_processor, text_embeds, victim_word_embeddings, victim_tokenizer,
                                 tau, device)
    if z_soft is None:
        return z_exact                                                                # nothing to differentiate
    return z_exact + (z_soft - z_soft.detach())


def clip_text_surrogate(clip_model, clip_processor, text_embeds, victim_word_embeddings, victim_tokenizer, tau, device):
    """The differentiable soft-token surrogate of `clip_text_embedding_st` (unit norm), or None without content."""
    tau = resolve_text_tau(tau, victim_word_embeddings.shape[1])
    E_map, allowed = victim_to_clip_vocab_bridge(clip_model, clip_processor, victim_tokenizer, device)
    vocab_n = F.normalize(victim_word_embeddings.detach().to(device), dim=1)
    cos = F.normalize(text_embeds.to(device), dim=1) @ vocab_n.T                    # [L, V]
    hard = cos.detach().argmax(dim=1).tolist()
    cls_id, sep_id = victim_tokenizer.cls_token_id, victim_tokenizer.sep_token_id
    start = hard.index(cls_id) + 1 if cls_id in hard else 0
    seps = [j for j in range(start, len(hard)) if hard[j] == sep_id]
    end = seps[-1] if seps else len(hard)
    special_ids = set(victim_tokenizer.all_special_ids)
    content = [j for j in range(start, end) if hard[j] not in special_ids][:clip_model.config.text_config.max_position_embeddings - 2]
    if not content:
        return None
    logits = (cos[content] / tau).masked_fill(~allowed, float("-inf"))
    soft = torch.softmax(logits, dim=-1) @ E_map                                      # [K, width]
    table = clip_model.text_model.embeddings.token_embedding.weight
    tok = clip_processor.tokenizer
    seq = torch.cat([table[tok.bos_token_id][None], soft, table[tok.eos_token_id][None]], dim=0)[None]
    z_soft = clip_text_features_from_token_embeds(clip_model, seq)
    return z_soft / z_soft.norm(p=2, dim=-1, keepdim=True)
