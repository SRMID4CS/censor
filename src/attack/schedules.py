"""lambda_cross(t) of the CWSF cross-modal term (prep_experiments Phase C, F2; flat key `clip_schedule`).

    legacy       the pre-F2 path in src/attack/closure.py, unchanged: `CLIP_confidence_schedule` false -> constant,
                 a mode -> lambda_0 * exp(-alpha * C) (or the `bell` decay). DEFAULT_CONFIG value (golden set).
    none         no CWSF term at all (the closure skips it; numerically = GIFD).
    constant     lambda_0.
    cosine_t     lambda_0 * (1 + cos(pi * t / T)) / 2: time only, no confidence.
    exp_conf     the paper's CWSF = the `legacy` scheduled branch (same code, so bit-equal); needs a confidence mode in
                 `CLIP_confidence_schedule` (cwsf / cxgia: global_min).
    warmup_conf  rho * lambda_0 until C >= theta_on (latched per restart and side), then
                 lambda_0 * exp(-alpha * (C - theta_on) / (1 - theta_on)): lambda_0 at switch-on, lambda_0 * e^-alpha at C = 1.

C is the confidence `CLIP_confidence_schedule` names (global_min = min(C_img, C_txt), paper l.572). t / T = the
closure side's own step and budget, set by the joint loops in `self._step_ctx[side]` (src/attack/joint.py).
"""
from __future__ import annotations

import math

import torch

NEEDS_STEP = ("cosine_t",)
NEEDS_CONF = ("exp_conf", "warmup_conf")


def cosine_t(lam0, t, T):
    if T is None or T <= 0:
        raise ValueError("clip_schedule=cosine_t needs the step budget T > 0 (src/attack/joint.py:_step_ctx)")
    return lam0 * 0.5 * (1.0 + math.cos(math.pi * min(t, T) / T))


def warmup_conf(lam0, conf, alpha, theta_on, rho, on):
    """(lambda, on): `on` is the latched switch of this restart / side; `conf` a scalar tensor or float."""
    c = float(conf)
    if not on and c >= theta_on:
        on = True
    if not on:
        return rho * lam0, on
    span = max(1.0 - theta_on, 1e-12)
    return lam0 * math.exp(-alpha * (c - theta_on) / span), on


def schedule_curve(schedule, lam0, conf_seq, alpha=2.0, theta_on=0.9, rho=0.1):
    """lambda(t) over a confidence sequence (tests and the Phase C report plot). exp_conf as the closure computes it."""
    T, out, on = len(conf_seq), [], False
    for t, c in enumerate(conf_seq):
        if schedule == "none":
            out.append(0.0)
        elif schedule == "constant":
            out.append(lam0)
        elif schedule == "cosine_t":
            out.append(cosine_t(lam0, t, T))
        elif schedule == "exp_conf":
            out.append(float(lam0 * torch.exp(-alpha * torch.tensor(c))))
        elif schedule == "warmup_conf":
            lam, on = warmup_conf(lam0, c, alpha, theta_on, rho, on)
            out.append(lam)
        else:
            raise ValueError(schedule)
    return out
