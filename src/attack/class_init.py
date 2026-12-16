"""BigGAN class choice on the joint GAN path (owner 2026-12-12, options 1 + 2 of the class report).

Before: `init_ys: optim` starts every restart from softmax(uniform(0, 1) logits), an almost even blend of the 1000
ImageNet classes. All restarts share that blend, the logits are optimised during layer 0 only (with z, one Adam
group), and whatever blend is left becomes the frozen condition vector of layers 1+ (src/attack/joint.py).

Option 1, screening (`ys_screen`): before layer 0, every class is scored by the bare gradient-matching cost of the
image BigGAN generates from that class and the restart's OWN initial z (`_score_trial`: matching only, no priors, no
graph). Restart r starts from its best class that no earlier restart has taken, so restarts also differ in class.
Option 2, optimisation: the screened class starts with softmax mass `ys_screen_prob`. `ys_lr` > 0 gives the logits
their own Adam group, with the layer's get_lr schedule shape. `ys_tau_end` < 1 anneals the softmax temperature
geometrically from 1 over layer 0, so a single class (on BigGAN's class manifold, not a blend) is frozen into
layers 1+.

DEFAULT_CONFIG keeps the legacy behaviour (ys_screen false, ys_lr 0 = one group with z, ys_tau_end 1). Only the
joint GAN path reads these keys; the unimodal src/attack/gifd.py path (verbatim move) does not.

Batch > 1 (F10, X14): one class row per image (`batch_rows`: the restart's start row repeated). Screening scores each
class with EVERY image of the batch generated from it (the observed gradient mixes the batch, so a class cannot be
scored for one image alone); restart r then gives its B images the B lowest-cost classes no earlier restart or image
took (slot 0 the best). With one image every function here does exactly what it did before.
"""
from __future__ import annotations

import logging
import math
import time

import torch

logger = logging.getLogger("inversefed.reconstruction_algorithms")


def screen_logit(prob: float, n_classes: int) -> float:
    """The logit L on one class (0 elsewhere) that gives it softmax mass `prob` among `n_classes`."""
    return math.log(prob * (n_classes - 1) / (1.0 - prob))


def assign_classes(scores: list[torch.Tensor]) -> list[int]:
    """Restart r takes its lowest-cost class that no restart < r has taken (scores[r]: one cost per class)."""
    taken, out = set(), []
    for s in scores:
        c = next(int(c) for c in torch.argsort(s, stable=True).tolist() if int(c) not in taken)
        taken.add(c)
        out.append(c)
    return out


def assign_classes_batch(scores: list[torch.Tensor], n_images: int) -> list[list[int]]:
    """Batch: restart r takes its `n_images` lowest-cost classes that no earlier restart / image took (slot order)."""
    taken, out = set(), []
    for s in scores:
        picks = []
        for c in torch.argsort(s, stable=True).tolist():
            if int(c) not in taken:
                picks.append(int(c))
                taken.add(int(c))
                if len(picks) == n_images:
                    break
        out.append(picks)
    return out


def batch_rows(ys: torch.Tensor, n_images: int) -> torch.Tensor:
    """Batch: the restart's start class row (1, K) repeated for each image (unchanged for one image)."""
    return ys if n_images == 1 or ys.shape[0] == n_images else ys.repeat(n_images, 1)


def tau_at(step: int, steps: int, tau_end: float) -> float:
    """Softmax temperature at `step` of a `steps`-step layer 0: 1 -> tau_end geometrically; exactly 1 if tau_end is 1."""
    if tau_end == 1.0 or steps <= 1:
        return 1.0
    return float(tau_end) ** (step / (steps - 1))


def class_probs(logits: torch.Tensor, tau: float) -> torch.Tensor:
    """softmax(logits / tau); tau 1 is the legacy expression (no division)."""
    if tau == 1.0:
        return torch.nn.functional.softmax(logits, dim=-1)
    return torch.nn.functional.softmax(logits / tau, dim=-1)


def screen_scores(rec, dummy_z, texts, indices, chunk: int = 25) -> list[torch.Tensor]:
    """Per restart: the matching cost of each class's image from that restart's initial z (CPU tensor of K)."""
    G = rec.G_io
    G.to(rec.device)   # joint_inter_optimizer moves it anyway; screening runs before that
    G.start_layer = 0
    k = G.config.num_classes
    eye = torch.eye(k, device=rec.device)
    out = []
    for z, txt in zip(dummy_z, texts):
        s = torch.empty(k)
        txt = txt.detach()
        n = z.shape[0]
        if n > 1:   # batch (F10): every image of the batch from class c, scored against the batch gradient
            step = max(1, chunk // n)
            for a in range(0, k, step):
                cls = list(range(a, min(a + step, k)))
                ys = eye[cls].repeat_interleave(n, dim=0)
                with torch.no_grad():
                    x = rec.gen_dummy_data(G, 'BigGAN', z.detach().repeat(len(cls), 1), ys=ys, start_layer=0)
                for j, c in enumerate(cls):
                    s[c] = float(rec._score_trial(x[j * n:(j + 1) * n], rec.input_data, txt, indices=indices))
            out.append(s)
            continue
        for a in range(0, k, chunk):
            ys = eye[a:a + chunk]
            with torch.no_grad():
                x = rec.gen_dummy_data(G, 'BigGAN', z.detach().expand(len(ys), -1), ys=ys, start_layer=0)
            for j in range(len(ys)):
                s[a + j] = float(rec._score_trial(x[j:j + 1], rec.input_data, txt, indices=indices))
        out.append(s)
    return out


def screen_init(rec, dummy_z, texts, indices) -> tuple[list[torch.Tensor], dict]:
    """ys_screen: the screened start logits per restart, and the report (classes, costs, seconds)."""
    cfg = rec.config
    k = rec.G_io.config.num_classes
    t0 = time.time()
    scores = screen_scores(rec, dummy_z, texts, indices)
    n = dummy_z[0].shape[0]
    logit = screen_logit(cfg['ys_screen_prob'], k)
    ys = []
    if n > 1:   # batch (F10): one screened class per image
        classes = assign_classes_batch(scores, n)
        for cs in classes:
            y = torch.zeros(n, k, device=rec.device)
            for row, c in enumerate(cs):
                y[row, c] = logit
            ys.append(y)
        cost = [[round(float(s[c]), 6) for c in cs] for s, cs in zip(scores, classes)]
    else:
        classes = assign_classes(scores)
        for c in classes:
            y = torch.zeros(1, k, device=rec.device)
            y[0, c] = logit
            ys.append(y)
        cost = [round(float(s[c]), 6) for s, c in zip(scores, classes)]
    secs = time.time() - t0
    report = {"seconds": round(secs, 1), "n_classes": k, "prob": cfg['ys_screen_prob'],
              "classes": classes,
              "cost": cost,
              "cost_median": [round(float(s.median()), 6) for s in scores],
              "top5": [torch.argsort(s, stable=True)[:5].tolist() for s in scores]}
    logger.info(f"[ys_screen] {k} classes x {len(classes)} restarts in {secs:.1f} s: classes {classes}, "
                f"cost {report['cost']} (median {report['cost_median']})")
    return ys, report


def layer0_record(ys_probs: torch.Tensor) -> dict:
    """The class distribution frozen into layers 1+: arg max and its mass (per image for a batch, F10)."""
    if ys_probs.dim() == 2 and ys_probs.shape[0] > 1:
        p = ys_probs.detach().float()
        return {"end_class": [int(c) for c in p.argmax(dim=1)], "end_prob": [round(float(v), 4) for v in p.max(dim=1).values]}
    p = ys_probs.detach().float().reshape(-1)
    return {"end_class": int(p.argmax()), "end_prob": round(float(p.max()), 4)}
