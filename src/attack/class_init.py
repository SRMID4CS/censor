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
    classes = assign_classes(scores)
    logit = screen_logit(cfg['ys_screen_prob'], k)
    ys = []
    for c in classes:
        y = torch.zeros(1, k, device=rec.device)
        y[0, c] = logit
        ys.append(y)
    secs = time.time() - t0
    report = {"seconds": round(secs, 1), "n_classes": k, "prob": cfg['ys_screen_prob'],
              "classes": classes,
              "cost": [round(float(s[c]), 6) for s, c in zip(scores, classes)],
              "cost_median": [round(float(s.median()), 6) for s in scores],
              "top5": [torch.argsort(s, stable=True)[:5].tolist() for s in scores]}
    logger.info(f"[ys_screen] {k} classes x {len(classes)} restarts in {secs:.1f} s: classes {classes}, "
                f"cost {report['cost']} (median {report['cost_median']})")
    return ys, report


def layer0_record(ys_probs: torch.Tensor) -> dict:
    """The class distribution frozen into layers 1+: arg max and its mass."""
    p = ys_probs.detach().float().reshape(-1)
    return {"end_class": int(p.argmax()), "end_prob": round(float(p.max()), 4)}
