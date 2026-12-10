"""Lean closure (`fast_closure`, owner 2026-12-11; docs/reviews/batched_restarts_FEASIBILITY.md).

TL1  fast_match.sim_cost / confidence / quality == reconstruction_costs(sim_cmpr0) / compute_confidence /
     compute_quality on the zero-filled full gradient (float64, every subset spec, B11 on and off), incl. the
     gradient through the matching loss. C_m / Q_m to 1e-6: the legacy functions accumulate in a float32
     torch.tensor(0.0) even on float64 gradients (real runs are float32 on both sides)
TL2  the closure with fast_closure on == off: loss, image / caption gradient and the stop-rule observation
     (float64; image and text closures; 'def', fedcola_* and list subsets; B11 on and off)
TL3  _fast_match sets quality_* / confidence_* to the legacy values (MMGIA / CWSF on)
TL4  unsupported settings fall back to the legacy body, bit for bit
TL5  sim_cmpr0's ratio-0 mask keeps every element (the topk the fast path skips is a no-op)
TL6  config: paper presets turn it on, golden presets keep it off, the validator wants a bool
"""
from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

from inversefed.indices_fedcola import select_indices_fedcola
from inversefed.reconstruction_algorithms import DEFAULT_CONFIG
from src.attack import fast_match as fm
from src.attack.closure import ClosureMixin, reachable_target
from src.attack.confidence import ConfidenceFusionMixin
from src.attack.costs import reconstruction_costs

D = torch.float64


class _MM(nn.Module):
    """FedCola-shaped victim (parameter names as select_indices_fedcola expects). The word table is reachable only
    from token ids (unreachable for the dummy caption, like BERT's), the head is never used (no gradient at all)."""

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        img = nn.Module(); img.conv = nn.Conv2d(3, 6, 3); img.pos = nn.Parameter(torch.zeros(6))
        txt = nn.Module(); txt.word = nn.Embedding(30, 6); txt.pos = nn.Parameter(torch.zeros(5, 6))
        self.embeddings = nn.ModuleList([img, txt])
        self.blockses = nn.ModuleList([nn.ModuleList([nn.Linear(6, 6), nn.Linear(6, 6)]),
                                       nn.ModuleList([nn.Linear(6, 6)])])
        self.head = nn.Linear(6, 3)
        for p in self.parameters():
            p.data = torch.randn(p.shape, generator=g, dtype=D) * 0.4
        self.double()

    def forward(self, xs, feat_out=True):
        x, t = xs
        im = torch.tanh(self.embeddings[0].conv(x)).mean((2, 3)) + self.embeddings[0].pos
        for blk in self.blockses[0]:
            im = torch.tanh(blk(im))
        te = self.embeddings[1].word(t) if not t.is_floating_point() else t
        tx = (te + self.embeddings[1].pos).mean(1)
        for blk in self.blockses[1]:
            tx = torch.tanh(blk(tx))
        return im, tx


def _loss(model, x, t):
    return torch.nn.functional.cosine_embedding_loss(*model([x, t]), torch.tensor([1.0], dtype=D))


class _Rec(ClosureMixin, ConfidenceFusionMixin):
    def __init__(self, **cfg):
        self.model = _MM()
        self.config = {**copy.deepcopy(DEFAULT_CONFIG), "model": "FedCola_IMG_TXT", "optim": "adam",
                       "cost_fn": "sim_cmpr0", "weights": {"total_variation": 1e-4}, "defense_method": None,
                       "bn_stat": 0, "image_norm": 0, "group_lazy": 0, "KLD": 0, "z_norm": 0,
                       "total_variation": 1e-3, "patch_prior": 0, "CLIP_loss": -1, "CLIP_fused_loss": -1,
                       "CLIP_confidence_loss": -1, "early_stop": "stop", **cfg}
        self.loss_fn = torch.nn.functional.cosine_embedding_loss
        self.do_group_mean = False
        self.dummy_z = None
        self.device = "cpu"


def _setup(**cfg):
    torch.manual_seed(3)
    rec = _Rec(**cfg)
    gt_x, gt_tok = torch.randn(1, 3, 7, 7, dtype=D), torch.randint(0, 30, (1, 5))
    params = list(rec.model.parameters())
    true = [g if g is not None else torch.zeros_like(p) for g, p in
            zip(torch.autograd.grad(_loss(rec.model, gt_x, gt_tok), params, allow_unused=True), params)]
    x0, t0 = torch.randn(1, 3, 7, 7, dtype=D) * 0.5, torch.randn(1, 5, 6, dtype=D) * 0.3
    return rec, true, x0, t0


SPECS = ["fedcola_img_block_img_emb", "fedcola_txt_block_txt_emb", "fedcola_img_emb", "def", [0, 1, 2, 9]]


def _legacy_terms(rec, true, x, t, spec, reach_only=True):
    params = list(rec.model.parameters())
    raw = torch.autograd.grad(_loss(rec.model, x, t), params, create_graph=True, allow_unused=True)
    unreach = tuple(g is None for g in raw)
    target = reachable_target(true, unreach) if reach_only and any(unreach) else true
    full = [g if g is not None else torch.zeros_like(p) for g, p in zip(raw, params)]
    img = select_indices_fedcola(rec.model, ["img_embedding", "img_blocks"])
    txt = select_indices_fedcola(rec.model, ["txt_embedding", "txt_blocks"])
    return (reconstruction_costs([full], target, cost_fn="sim_cmpr0", indices=spec, weights={}, model=rec.model),
            rec.compute_confidence(full, target, img), rec.compute_confidence(full, target, txt),
            rec.compute_quality(full, target, img), rec.compute_quality(full, target, txt))


def _fast_terms(rec, true, x, t, spec, reach_only=True):
    plan = fm.make_plan(rec.model, spec, True)
    g = torch.autograd.grad(_loss(rec.model, x, t), [plan.params[k] for k in plan.need], create_graph=True,
                            allow_unused=True)
    grads = dict(zip(plan.need, g))
    unreach = tuple(grads[k] is None if k in grads else False for k in range(len(plan.params)))
    target = reachable_target(true, unreach) if reach_only and any(unreach) else true
    c = fm.TargetCache()
    return (fm.sim_cost(grads, target, plan.sub, c),
            fm.confidence(grads, target, plan.img_all, c), fm.confidence(grads, target, plan.txt_all, c),
            fm.quality(grads, target, plan.img_all, c), fm.quality(grads, target, plan.txt_all, c))


@pytest.mark.parametrize("reach_only", [True, False])
@pytest.mark.parametrize("spec", SPECS, ids=[str(s) for s in SPECS])
def test_tl1_terms_equal_legacy(spec, reach_only):
    rec, true, x0, t0 = _setup()
    xa, xb = x0.clone().requires_grad_(True), x0.clone().requires_grad_(True)
    a = _legacy_terms(rec, true, xa, t0, spec, reach_only)
    b = _fast_terms(rec, true, xb, t0, spec, reach_only)
    assert torch.allclose(a[0], b[0], rtol=0, atol=1e-12)               # the matching cost: float64 throughout
    for u, v in zip(a[1:], b[1:]):                                        # C_m / Q_m: legacy accumulates in a float32
        assert torch.allclose(u.double(), v.double(), rtol=0, atol=1e-6), (u, v)   # torch.tensor(0.0)
    a[0].backward(); b[0].backward()                                       # the matching loss' image gradient
    assert torch.allclose(xa.grad, xb.grad, rtol=0, atol=1e-12)
    assert 0 < float(a[1].detach()) < 1 and float(a[3].detach()) >= 0       # non-trivial values were compared


def _run_closure(rec, x0, t0, true, spec, side):
    x, t = x0.clone().requires_grad_(side == "img"), t0.clone().requires_grad_(side == "txt")
    own = x if side == "img" else t
    opt = torch.optim.SGD([own], lr=0.0)
    loss = rec._gradient_closure(opt, x, [true], t, [0] * 7, indices=spec, modality=side, side=side)()
    return loss.detach(), own.grad.detach().clone(), rec._es_obs


@pytest.mark.parametrize("reach_only", [True, False])
@pytest.mark.parametrize("side", ["img", "txt"])
@pytest.mark.parametrize("spec", SPECS, ids=[str(s) for s in SPECS])
def test_tl2_closure_fast_equals_legacy(spec, side, reach_only):
    rec, true, x0, t0 = _setup(match_reachable_only=reach_only)
    la, ga, oa = _run_closure(rec, x0, t0, true, spec, side)
    rec.config["fast_closure"] = True
    lb, gb, ob = _run_closure(rec, x0, t0, true, spec, side)
    assert rec._fast_plans and all(p is not None for p in rec._fast_plans.values())   # the fast path did run
    assert torch.allclose(la, lb, rtol=0, atol=1e-12) and torch.allclose(ga, gb, rtol=0, atol=1e-12)
    assert ob[0] == pytest.approx(oa[0], abs=1e-12)                        # matching loss
    assert ob[1:] == pytest.approx(oa[1:], abs=1e-6)                       # C_img, C_txt (legacy float32 accumulator)


def test_tl3_fast_match_sets_quality_and_confidence():
    rec, true, x0, t0 = _setup(CLIP_fused_loss=1.0, CLIP_confidence_loss=1.0)
    rec.config["fast_closure"] = True
    plan = rec._fast_plan("fedcola_img_block_img_emb", True)
    loss = _loss(rec.model, x0.clone().requires_grad_(True), t0)
    rec_loss, es = rec._fast_match(plan, loss, true, True)
    ref = _legacy_terms(rec, true, x0.clone().requires_grad_(True), t0, "fedcola_img_block_img_emb")
    for name, v in zip(("confidence_img", "confidence_txt", "quality_img", "quality_txt"), ref[1:]):
        assert torch.allclose(getattr(rec, name).double(), v.double(), rtol=0, atol=1e-6), name
    assert torch.allclose(rec_loss, ref[0], rtol=0, atol=1e-12)
    assert es == pytest.approx((float(ref[1].detach()), float(ref[2].detach())), abs=1e-6)
    assert rec.confidence_img.requires_grad                               # still a graph term, as in legacy


@pytest.mark.parametrize("cfg,spec", [({"cost_fn": "l2"}, "def"), ({"cost_fn": "sim_cmpr0.5"}, "def"),
                                      ({"weights": "linear"}, "def"), ({}, "top10"), ({}, "batch")])
def test_tl4_unsupported_falls_back_bit_for_bit(cfg, spec):
    rec, true, x0, t0 = _setup(**cfg)
    why = fm.fast_supported(rec.config, spec, rec.model, len(list(rec.model.parameters())))
    assert why
    torch.manual_seed(5); la, ga, _ = _run_closure(rec, x0, t0, true, spec, "img")
    rec.config["fast_closure"] = True
    torch.manual_seed(5); lb, gb, _ = _run_closure(rec, x0, t0, true, spec, "img")
    assert list(rec._fast_plans.values()) == [None]
    assert torch.equal(la, lb) and torch.equal(ga, gb)


def test_tl4_legacy_defence_falls_back():
    rec, *_ = _setup(defense_method=["clipping"])
    assert "defense_method" in fm.fast_supported(rec.config, "def", rec.model, 10)


@pytest.mark.parametrize("none", [None, "None", [], ""])
def test_tl4_no_defence_spellings_take_the_fast_path(none):
    """The committed configs write defense_method: 'None' (a string; the legacy block is a no-op for it)."""
    rec, true, x0, t0 = _setup(defense_method=none)
    assert fm.fast_supported(rec.config, "def", rec.model, 10) == ""
    la, ga, _ = _run_closure(rec, x0, t0, true, "fedcola_img_block_img_emb", "img")
    rec.config["fast_closure"] = True
    lb, gb, _ = _run_closure(rec, x0, t0, true, "fedcola_img_block_img_emb", "img")
    assert list(rec._fast_plans.values())[0] is not None
    assert torch.allclose(la, lb, rtol=0, atol=1e-12) and torch.allclose(ga, gb, rtol=0, atol=1e-12)


def test_tl5_sim_cmpr0_mask_is_all_ones():
    torch.manual_seed(0)
    trial = [[torch.randn(4, 3, dtype=D), torch.randn(7, dtype=D)]]
    target = [torch.randn(4, 3, dtype=D) * torch.tensor([0.0, 1.0, 1e-9], dtype=D), torch.randn(7, dtype=D)]
    a = reconstruction_costs(trial, target, cost_fn="sim_cmpr0", indices="def", weights={})
    b = reconstruction_costs(trial, target, cost_fn="sim", indices="def", weights={})
    assert torch.allclose(a, b, rtol=0, atol=1e-15)


def test_tl6_config():
    from src.config import compose_attack, to_legacy, validate_legacy_cfg
    budget = ["attack.budget.img_max_iterations=10", "attack.budget.txt_max_iterations=10"]   # GAN-free presets
    for preset in ("cxgia", "gifd", "ig", "msgi"):
        extra = budget if preset == "ig" else []                          # msgi fixes its own budget
        flat, _ = to_legacy(compose_attack([f"attack={preset}", "targets=coco_mm", "model=fedcola_d6"] + extra))
        assert flat["fast_closure"] is True, preset
    flat, _ = to_legacy(compose_attack(["experiment=golden_G1"]))
    assert flat.get("fast_closure", DEFAULT_CONFIG["fast_closure"]) is False
    assert DEFAULT_CONFIG["fast_closure"] is False
    bad = {**flat, "fast_closure": "yes"}
    with pytest.raises(ValueError, match="fast_closure"):
        validate_legacy_cfg(bad)
