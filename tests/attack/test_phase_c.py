"""prep_experiments Phase C features (docs/reviews/prep_phaseC_REPORT.md).

TC-F1   trace: lines only on due steps, with the term values; trace on / off -> identical loss and gradient
TC-F2   clip_schedule: lambda(t) shapes, warm-up latch, exp_conf = the legacy CWSF formula; validator rules
TC-F3   img_match_weight = 0 -> the image gets exactly zero gradient from matching; 1 -> unchanged
TC-F5   multipliers: x1 byte-equal flat, x3 scales exactly the mapped keys, the CLIP off gate is never scaled
TC-F6   grp: subsets resolve on ViT / ResNet-shaped victims; msgi candidates; select ranks (text never = budget + 1)
TC-F7   dp_gauss / topk: identity cases bit-equal, clip bound, kept count, own RNG stream; validator
TC-F8   cxgia == cwsf (same run key), uniform steps everywhere
TC-F9   caption ids for unrelated pairs
"""
from __future__ import annotations

import copy
import json
import math

import pytest
import torch
from torch import nn

from inversefed.reconstruction_algorithms import DEFAULT_CONFIG
from src.attack import schedules
from src.attack.closure import ClosureMixin
from src.attack.confidence import ConfidenceFusionMixin
from src.config import validate_legacy_cfg


# ---------------------------------------------------------------- tiny closure harness (FedCola_IMG path, no CLIP)
class _Victim(nn.Module):
    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.conv = nn.Conv2d(3, 4, 3)
        self.head = nn.Linear(4 * 6 * 6, 5)
        for p in self.parameters():
            p.data = torch.randn(p.shape, generator=g) * 0.3

    def forward(self, xs):
        x = xs[0]
        return [self.head(torch.tanh(self.conv(x)).flatten(1))]


class _Rec(ClosureMixin, ConfidenceFusionMixin):
    def __init__(self, **cfg):
        self.model = _Victim()
        self.config = {**copy.deepcopy(DEFAULT_CONFIG), "model": "FedCola_IMG", "optim": "adam", "cost_fn": "sim",
                       "defense_method": None, "bn_stat": 0, "image_norm": 0, "group_lazy": 0, "KLD": 0,
                       "total_variation": 1e-2, "patch_prior": 0, "CLIP_loss": -1, "early_stop": "none", **cfg}
        self.loss_fn = torch.nn.CrossEntropyLoss()
        self.do_group_mean = False
        self.dummy_z = None
        self.device = "cpu"


def _closure_grad(rec, x0, label, true_grad, ctx=None):
    x = x0.clone().requires_grad_(True)
    if ctx is not None:
        rec._step_ctx = {"img": ctx}
    losses = [0] * 7
    opt = torch.optim.SGD([x], lr=0.0)
    loss = rec._gradient_closure(opt, x, [true_grad], label, losses, indices="def", modality="img", side="img")()
    return loss.detach(), x.grad.detach().clone()


def _setup():
    torch.manual_seed(1)
    rec = _Rec()
    label = torch.tensor([2])
    gt = torch.randn(1, 3, 8, 8)
    true = list(torch.autograd.grad(rec.loss_fn(rec.model([gt])[0], label), rec.model.parameters()))
    return rec, gt, label, true


def test_tc_f3_match_weight_zero_leaves_only_priors():
    rec, gt, label, true = _setup()
    x0 = torch.randn_like(gt)
    rec.config.update(total_variation=0)
    _, g1 = _closure_grad(rec, x0, label, true)
    assert g1.abs().sum() > 0
    rec.config["img_match_weight"] = 0.0
    loss0, g0 = _closure_grad(rec, x0, label, true)
    assert torch.count_nonzero(g0) == 0 and loss0 == 0                    # no image gradient from matching
    rec.config.update(total_variation=1e-2)
    _, gtv = _closure_grad(rec, x0, label, true)
    from inversefed.metrics import total_variation as TV
    xr = x0.clone().requires_grad_(True)
    (1e-2 * TV(xr)).backward()
    assert torch.allclose(gtv, xr.grad)                                    # prior-only: exactly the TV gradient


def test_tc_f3_match_weight_one_is_bit_identical():
    rec, gt, label, true = _setup()
    x0 = torch.randn_like(gt)
    l_a, g_a = _closure_grad(rec, x0, label, true)
    rec.config["img_match_weight"] = 1.0
    l_b, g_b = _closure_grad(rec, x0, label, true)
    assert torch.equal(l_a, l_b) and torch.equal(g_a, g_b)


def test_tc_f1_trace_lines_and_no_effect(tmp_path):
    from src.attack.trace import Tracer
    rec, gt, label, true = _setup()
    x0 = torch.randn_like(gt)
    ref = [_closure_grad(rec, x0, label, true, ctx=(t, 10, None, 0)) for t in range(4)]
    rec._tracer = Tracer(tmp_path / "trace.jsonl", every=2, target_id=7)
    got = [_closure_grad(rec, x0, label, true, ctx=(t, 10, None, 0)) for t in range(4)]
    rec._tracer.close()
    for (la, ga), (lb, gb) in zip(ref, got):
        assert torch.equal(la, lb) and torch.equal(ga, gb)                # tracing changes nothing
    lines = [json.loads(s) for s in (tmp_path / "trace.jsonl").read_text().splitlines()]
    assert [r["t"] for r in lines] == [0, 2]
    r = lines[0]
    assert r["side"] == "img" and r["target_id"] == 7 and r["T"] == 10 and r["restart"] == 0
    assert r["match"] == pytest.approx(r["match_w"]) and r["tv_w"] == pytest.approx(1e-2 * r["tv"])
    assert r["total"] == pytest.approx(r["match_w"] + r["tv_w"], rel=1e-5)


def test_tc_f1_no_context_no_line(tmp_path):
    from src.attack.trace import Tracer
    rec, gt, label, true = _setup()
    rec._tracer = Tracer(tmp_path / "t.jsonl", every=1)
    _closure_grad(rec, torch.randn_like(gt), label, true)                  # legacy caller: no step context
    rec._tracer.close()
    assert rec._tracer.lines == 0


# ---------------------------------------------------------------- F2 schedules
def test_tc_f2_curves():
    conf = [i / 99 for i in range(100)]
    assert schedules.schedule_curve("none", 0.1, conf) == [0.0] * 100
    assert schedules.schedule_curve("constant", 0.1, conf) == [0.1] * 100
    cos = schedules.schedule_curve("cosine_t", 0.1, conf)
    assert cos[0] == pytest.approx(0.1) and cos[50] == pytest.approx(0.05 * (1 + math.cos(math.pi * 0.5)))
    assert all(a >= b for a, b in zip(cos, cos[1:]))
    ex = schedules.schedule_curve("exp_conf", 0.1, conf, alpha=2.0)
    assert ex[0] == pytest.approx(0.1) and ex[-1] == pytest.approx(0.1 * math.exp(-2.0))
    lam0, alpha = torch.tensor(0.1), 2.0                                  # the closure's legacy expression, bit for bit
    assert ex[37] == float(lam0 * torch.exp(-alpha * torch.tensor(conf[37])))


def test_tc_f2_warmup_latch():
    conf = [0.2, 0.5, 0.95, 0.6, 1.0]
    w = schedules.schedule_curve("warmup_conf", 0.1, conf, alpha=2.0, theta_on=0.9, rho=0.1)
    assert w[0] == w[1] == pytest.approx(0.01)                            # rho * lambda_0 before switch-on
    assert w[2] == pytest.approx(0.1 * math.exp(-2.0 * 0.05 / 0.1))       # on at C >= theta
    assert w[3] > w[2]                                                    # latched: C fell, still on (no warm-up)
    assert w[4] == pytest.approx(0.1 * math.exp(-2.0))                    # lambda_0 * e^-alpha at C = 1


def test_tc_f2_cosine_needs_budget():
    with pytest.raises(ValueError):
        schedules.cosine_t(0.1, 0, 0)


@pytest.mark.parametrize("bad", [{"clip_schedule": "linear"},
                                 {"clip_schedule": "exp_conf", "CLIP_confidence_loss": 0.1,
                                  "CLIP_confidence_schedule": False},
                                 {"clip_warmup_theta": 1.0}, {"img_match_weight": -1}, {"trace_every": 1.5},
                                 {"true_gradient_only": "yes"}])
def test_tc_f2_validator_rejects(bad):
    with pytest.raises(ValueError):
        validate_legacy_cfg({"optim": "GAN_free", **bad})


# ---------------------------------------------------------------- F5 multipliers
def test_tc_f5_multipliers():
    from tests.config.test_paper_presets import _flat
    base = _flat("cxgia", "coco_mm")[1]
    assert _flat("cxgia", "coco_mm", extra=["attack.mult.clip=1"])[1] == base
    m = _flat("cxgia", "coco_mm", extra=["attack.mult.clip=3", "attack.mult.tv=0.1", "attack.mult.alpha=10"])[1]
    assert m["CLIP_confidence_loss"] == pytest.approx(3 * base["CLIP_confidence_loss"])
    assert m["CLIP_lambda_txt"] == pytest.approx(3 * base["CLIP_lambda_txt"])
    assert m["CLIP_fused_loss"] == base["CLIP_fused_loss"] == -1             # off gate untouched
    assert m["total_variation"] == pytest.approx(0.1 * base["total_variation"])
    assert m["CLIP_confidence_alpha"] == pytest.approx(10 * base["CLIP_confidence_alpha"])
    assert m["patch_prior"] == base["patch_prior"]
    with pytest.raises(Exception):
        _flat("cxgia", "coco_mm", extra=["+attack.mult.lr=2"])


# ---------------------------------------------------------------- F6 subsets / MSGI
class _Named(nn.Module):
    """Parameter names shaped like mome_resnet18_full_depth6 (full_resnet) or the ViT d6 victim."""

    def __init__(self, resnet):
        super().__init__()
        img = nn.ModuleDict({k: nn.Linear(2, 2) for k in ("conv1", "bn1", "layer1", "layer2", "layer3", "layer4",
                                                          "projection")}) if resnet else \
            nn.ModuleDict({"embed": nn.Linear(2, 2)})
        self.embeddings = nn.ModuleList([img, nn.ModuleDict({"text_embeddings": nn.Linear(2, 2)})])
        self.blockses = nn.ModuleList([nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2)),
                                       nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))])
        self.norm = nn.LayerNorm(2)
        self.full_resnet = resnet


def test_tc_f6_group_resolution():
    from src.attack.subsets import param_groups, resolve_subset
    m = _Named(resnet=True)
    names = [n for n, _ in m.named_parameters()]
    g = param_groups(m)
    assert [names[i] for i in g["img_embedding.layer4"]] == ["embeddings.0.layer4.weight", "embeddings.0.layer4.bias"]
    late = resolve_subset(m, "grp:img_embedding.layer4+img_embedding.projection")
    assert [names[i] for i in late] == [f"embeddings.0.{k}.{w}" for k in ("layer4", "projection")
                                        for w in ("weight", "bias")]
    assert resolve_subset(m, "fedcola_img_emb") == "fedcola_img_emb"     # legacy strings pass through
    with pytest.raises(ValueError):
        resolve_subset(m, "grp:img_blocks")                               # bypassed in full_resnet
    with pytest.raises(ValueError):
        resolve_subset(m, "grp:img_embedding.layer9")


@pytest.mark.parametrize("resnet", [True, False])
def test_tc_f6_candidates_partition(resnet):
    from src.attack.subsets import msgi_candidates, param_groups, resolve_subset
    m = _Named(resnet)
    c = msgi_candidates(m)
    assert set(c["txt"]) == {"emb", "blocks", "emb_blocks", "def"}
    if resnet:
        parts = [set(resolve_subset(m, c["img"][k])) for k in ("early", "mid", "late")]
        assert set().union(*parts) == set(param_groups(m)["img_embedding"])   # early / mid / late cover the ResNet
        assert sum(map(len, parts)) == len(param_groups(m)["img_embedding"])  # ... exactly once
    else:
        assert set(c["img"]) == {"emb", "blocks", "emb_blocks", "def"}


def test_tc_f6_select_rank():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "exp"))
    import msgi
    rows = [{"img_indices": "a", "lpips_vgg": "0.5"}, {"img_indices": "a", "lpips_vgg": "0.7"},
            {"img_indices": "b", "lpips_vgg": "0.4"}]
    assert [r[0] for r in msgi.rank(rows, "img")] == ["b", "a"]
    rows = [{"txt_indices": "x", "text_perf_iter": "-1", "txt_steps": "100"},
            {"txt_indices": "y", "text_perf_iter": "90", "txt_steps": "100"}]
    r = msgi.rank(rows, "txt")
    assert [s for s, _, _ in r] == ["y", "x"] and r[1][1] == 101         # never = budget + 1


# ---------------------------------------------------------------- F7 defences
def _g():
    g = torch.Generator().manual_seed(3)
    return [torch.randn(4, 5, generator=g), torch.randn(7, generator=g)]


def test_tc_f7_identity_cases():
    from src.defences import apply_defence
    g = _g()
    norm = torch.norm(torch.stack([t.norm() for t in g])).item()
    out, _ = apply_defence(g, "dp_gauss", 0.0, clip=norm * 2, seed=1)
    assert all(torch.equal(a, b) for a, b in zip(out, g))
    out, _ = apply_defence(g, "topk", 100, seed=1)
    assert all(torch.equal(a, b) for a, b in zip(out, g))
    out, info = apply_defence(g, "none", 0)
    assert out is g and info["defence"] == "none"


def test_tc_f7_dp_clip_noise_and_rng():
    from src.defences import apply_defence
    g = _g()
    clipped, _ = apply_defence(g, "dp_gauss", 0.0, clip=1.0, seed=1)
    assert torch.norm(torch.stack([t.norm() for t in clipped])).item() == pytest.approx(1.0, rel=1e-5)
    torch.manual_seed(123)
    before = torch.rand(1)
    torch.manual_seed(123)
    a, info = apply_defence(g, "dp_gauss", 0.5, clip=1.0, seed=7)
    assert torch.equal(torch.rand(1), before)                             # the global RNG stream is untouched
    b, _ = apply_defence(g, "dp_gauss", 0.5, clip=1.0, seed=7)
    assert all(torch.equal(x, y) for x, y in zip(a, b))                   # same seed -> same noise
    noise = torch.cat([(x - c).flatten() for x, c in zip(a, clipped)])
    assert noise.std().item() == pytest.approx(0.5, rel=0.4) and info["noise_seed"] == 7


def test_tc_f7_topk_count():
    from src.defences import topk
    g = _g()
    out = topk(g, 10)
    for o, t in zip(out, g):
        k = math.ceil(0.1 * t.numel())
        assert torch.count_nonzero(o) == k
        assert o.abs().max() == t.abs().max()                             # the largest entries are the kept ones


@pytest.mark.parametrize("bad", [{"defence": "censor"}, {"defence": "dp_gauss", "defence_strength": 0.1},
                                 {"defence": "dp_gauss", "defence_strength": 0.1, "defence_clip": "auto"},
                                 {"defence": "topk", "defence_strength": 0},
                                 {"defence": "topk", "defence_strength": 10, "defense_method": "noise"}])
def test_tc_f7_validator(bad):
    with pytest.raises(ValueError):
        validate_legacy_cfg({"optim": "GAN_free", **bad})


def test_tc_f7_auto_clip_needs_calibration(tmp_path, monkeypatch):
    from src.config import legacy
    monkeypatch.setattr(legacy, "DP_CLIP_FILE", tmp_path / "dp_clip.yaml")
    flat = {"defence": "dp_gauss", "defence_clip": "auto", "dataset": "Coco"}
    with pytest.raises(ValueError, match="defence_calibrate"):
        legacy.resolve_defence_clip(dict(flat), ["--model_name", "m"])
    (tmp_path / "dp_clip.yaml").write_text("m: {Coco: 2.5}\n")
    assert legacy.resolve_defence_clip(dict(flat), ["--model_name", "m"])["defence_clip"] == 2.5
    other = {"defence": "topk", "defence_clip": "auto"}
    assert legacy.resolve_defence_clip(dict(other), [])["defence_clip"] == "auto"


# ---------------------------------------------------------------- F8 / F9
def test_tc_f8_cxgia_is_cwsf_plus_the_text_side_change():
    """Owner 2026-12-18 (after X02): cxgia = cwsf (exp_conf) + text lambda 0.001 + clip_txt_gate conf, nothing else;
    cwsf keeps the pre-change form, so the finished X02 / X16P cells (now planned on cwsf) keep their keys."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "exp"))
    import common
    flat = {a: common.resolve([f"attack={a}", "targets=coco_mm", "model=fedcola_d6"])[0] for a in ("cxgia", "cwsf")}
    diff = {k for k in set(flat["cxgia"]) | set(flat["cwsf"]) if flat["cxgia"].get(k) != flat["cwsf"].get(k)} - {"exp_name"}
    assert diff == {"CLIP_lambda_txt", "clip_txt_gate"}
    assert flat["cxgia"]["CLIP_lambda_txt"] == 0.001 and flat["cxgia"]["clip_txt_gate"] == "conf"
    assert flat["cwsf"]["CLIP_lambda_txt"] == 0.01 and "clip_txt_gate" not in flat["cwsf"]
    assert flat["cxgia"]["clip_schedule"] == "exp_conf"


@pytest.mark.parametrize("model,n,off,expect", [("FedCola_IMG_TXT", 1, 5, [15]), ("FedCola_IMG_TXT", 1, -1, [10]),
                                                ("FedCola_IMG", 1, 5, [10]), ("FedCola_IMG_TXT", 2, 5, [10])])
def test_tc_f9_caption_ids(model, n, off, expect):
    from src.pipeline.attack_run import caption_ids_for
    assert caption_ids_for({"model": model, "num_images": n, "unrelated_target_offset": off}, [10]) == expect
