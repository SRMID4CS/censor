"""Exact reuse of CLIP embeddings inside one attack (`clip_cache`, speed_optimizations 2026-12-11).

Two values the closures recompute although nothing changed:
  - the CLIP text embedding of the decoded caption (a no-grad constant of the STRING): the image closure and the text
    closure's straight-through term (`clip_text_embedding_st`'s forward value) embed the same string in one step, and
    once the caption has converged the string repeats from step to step;
  - on the GAN path, the text closure embeds (no grad) the very image the image closure just embedded.
The text entry is keyed by (CLIP model, string); the image entry is used only when the new image is EQUAL to the last
one embedded (`torch.equal`), otherwise recomputed. Values are returned detached (both consumers use them as constants).
Same numbers as recomputing under the run's deterministic kernels (checked on GPU: identical metrics, see
docs/reviews/speed_optimizations_PHASE2.md; unit tests tests/attack/test_clip_cache.py).
"""
from __future__ import annotations

from collections import OrderedDict

import torch


class ClipCache:
    def __init__(self, max_text=64):
        self._text = OrderedDict()
        self._max_text = max_text
        self._img = None
        self.hits = {"text": 0, "image": 0}
        self.misses = {"text": 0, "image": 0}

    def text(self, key, compute):
        """The cached embedding for `key`, else `compute()` (stored detached; least recently used dropped)."""
        hit = self._text.get(key)
        if hit is not None:
            self._text.move_to_end(key)
            self.hits["text"] += 1
            return hit
        self.misses["text"] += 1
        z = compute().detach()
        self._text[key] = z
        if len(self._text) > self._max_text:
            self._text.popitem(last=False)
        return z

    def image_put(self, image, z):
        """Remember the embedding `z` of `image` (both stored detached; the image is copied)."""
        self._img = (image.detach().clone(), z.detach())

    def image_get(self, image):
        """The embedding of the last stored image if `image` equals it exactly, else None."""
        if self._img is not None and self._img[0].shape == image.shape and self._img[0].device == image.device \
                and torch.equal(self._img[0], image.detach()):
            self.hits["image"] += 1
            return self._img[1]
        self.misses["image"] += 1
        return None
