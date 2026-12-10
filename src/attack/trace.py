"""Per-step trace of the attack's loss terms (prep_experiments Phase C, F1; ledger B50). Flat keys:

  trace_every       N > 0: one JSON line per closure call whose step t is a multiple of N (both sides, every restart);
                    0 = off (DEFAULT_CONFIG, golden). Cheap: only values the closure already computed (.item()).
  trace_eval_every  N > 0: the image-side line also carries LPIPS-VGG / PSNR / CLIP sim against the TRUE image
                    (evaluation only, never fed back); 0 = off. Costs one LPIPS + one CLIP forward per traced step.

A line: target_id, side, restart, layer, t, T, wall (s since the target's attack started), match (raw gradient-matching
loss) and match_w (x img_match_weight, F3), each prior's raw value and weight x value (tv, patch, kld, image_norm),
the CLIP term (clip raw, lambda, clip_w = lambda x raw), w_img / w_txt, C_img / C_txt, Q_img / Q_txt, sim_cross
(CLIP sim of the current image and caption), total. Written to <run dir>/trace_<target>.jsonl.

Nothing here changes the attack: values are read with .item() after they were computed, the evaluation runs under
no_grad and draws no random numbers (test: trace on / off give identical results, tests/attack/test_phase_c.py).
"""
from __future__ import annotations

import json
import time

import torch


class Tracer:
    def __init__(self, path, every, eval_every=0, target_id=None, gt_image=None, mean_std=None, device=None,
                 clip=None):
        self.path, self.every, self.eval_every = str(path), int(every), int(eval_every)
        self.target_id, self.device = target_id, device
        self.gt, self.mean_std = gt_image, mean_std
        self._clip, self._lpips, self._z_true = clip, None, None
        self.t0 = time.perf_counter()
        self.lines = 0
        self._f = open(self.path, "a", encoding="utf-8")

    def due(self, ctx):
        return self.every > 0 and ctx is not None and ctx[0] % self.every == 0

    def eval_due(self, ctx):
        return (self.eval_every > 0 and self.gt is not None and ctx is not None and ctx[0] % self.eval_every == 0)

    def _models(self):
        """LPIPS-VGG and CLIP, built on first use INSIDE a forked RNG state: building a network draws its init weights
        from the global generators, which would otherwise shift every later random draw of the attack."""
        if self._lpips is None or self._clip is None:
            devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
            with torch.random.fork_rng(devices=devices):
                return self._build_models()
        return self._lpips, self._clip

    def _build_models(self):
        if self._lpips is None:
            import lpips
            self._lpips = lpips.LPIPS(net="vgg", spatial=False, verbose=False).to(self.device).eval()
        if self._clip is None:
            from transformers import AutoProcessor, CLIPModel
            m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(self.device).eval()
            self._clip = (m, AutoProcessor.from_pretrained("openai/clip-vit-base-patch32"))
        return self._lpips, self._clip

    @torch.no_grad()
    def evaluate(self, x):
        """LPIPS-VGG, PSNR and CLIP image-image sim of the dummy image `x` (victim-normalised) vs the true image."""
        from inversefed.metrics import psnr
        from src.attack.cross_modal import clip_image_embedding
        lp, (cm, cp) = self._models()
        dm, ds = self.mean_std
        x01 = torch.clamp(x.detach() * ds + dm, 0, 1)
        gt01 = torch.clamp(self.gt * ds + dm, 0, 1)
        if self._z_true is None:
            self._z_true = clip_image_embedding(cm, cp, gt01, self.device)
        z = clip_image_embedding(cm, cp, x01, self.device)
        return {"lpips_vgg": lp(x01, gt01, normalize=True).mean().item(), "psnr": float(psnr(x01, gt01, factor=1)),
                "clip_sim_true_img": torch.nn.functional.cosine_similarity(z, self._z_true, dim=-1).mean().item()}

    def write(self, rec):
        rec = {"target_id": self.target_id, "wall": round(time.perf_counter() - self.t0, 3), **rec}
        self._f.write(json.dumps(rec, default=_num) + "\n")
        self._f.flush()
        self.lines += 1

    def close(self):
        if not self._f.closed:
            self._f.close()


def _num(v):
    if torch.is_tensor(v):
        return v.detach().float().mean().item()
    return float(v)
