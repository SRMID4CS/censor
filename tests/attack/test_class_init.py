"""BigGAN class choice on the joint GAN path (src/attack/class_init.py; owner 2026-12-12).

TCI1  screen_logit gives the screened class exactly ys_screen_prob of the softmax mass
TCI2  assign_classes: each restart takes its lowest-cost class not taken by an earlier restart (ties: lowest index)
TCI3  tau_at runs 1 -> tau_end geometrically and is exactly 1 when tau_end is 1; class_probs(tau=1) is bit-identical to
      the legacy softmax expression
TCI4  screen_init on a stub reconstructor: scores every class from the restart's own z, picks distinct classes, builds
      the start logits and the report; the matching cost is called on single images with the restart's text
TCI5  config: paper presets screen, own class lr 0.1, blend kept (no anneal); the golden experiment keeps the legacy
      values; bad values are refused
"""
from __future__ import annotations

import types

import pytest
import torch

from src.attack import class_init as CI


def test_tci1_screen_logit():
    for k, p in ((1000, 0.5), (1000, 0.9), (7, 0.3)):
        y = torch.zeros(k, dtype=torch.float64)
        y[3] = CI.screen_logit(p, k)
        assert torch.softmax(y, -1)[3].item() == pytest.approx(p, abs=1e-12)


def test_tci2_assign_classes():
    s = [torch.tensor([3., 1., 2., 0.5]), torch.tensor([9., 9., 9., 0.1]), torch.tensor([0., 0., 5., 5.])]
    # restart 1's best (3) is taken -> its next best, lowest index on ties (0); restart 2: 0 taken -> 1 (also cost 0)
    assert CI.assign_classes(s) == [3, 0, 1]


def test_tci3_tau_and_probs():
    assert [CI.tau_at(t, 10, 1.0) for t in (0, 5, 9)] == [1.0, 1.0, 1.0]
    assert CI.tau_at(0, 11, 0.1) == 1.0 and CI.tau_at(10, 11, 0.1) == pytest.approx(0.1)
    assert CI.tau_at(5, 11, 0.1) == pytest.approx(0.1 ** 0.5)
    assert CI.tau_at(0, 1, 0.1) == 1.0
    y = torch.rand(1, 1000)
    assert torch.equal(CI.class_probs(y, 1.0), torch.nn.functional.softmax(y, dim=-1))
    assert CI.class_probs(y, 0.1).max() > CI.class_probs(y, 1.0).max()


class _G:
    def __init__(self, k):
        self.config = types.SimpleNamespace(num_classes=k)
        self.start_layer = 5
        self.device = None

    def to(self, device):
        self.device = device
        return self


class _Rec:
    """Stub: the 'image' of class c from z is z[0] + c; its matching cost is |image - target_r|, target per text."""
    def __init__(self, k):
        self.G_io, self.device, self.input_data = _G(k), "cpu", ["grad"]
        self.config = {"ys_screen_prob": 0.5}
        self.calls = []

    def gen_dummy_data(self, G, name, z, ys=None, start_layer=0):
        assert name == "BigGAN" and start_layer == 0 and G.start_layer == 0 and z.shape[0] == ys.shape[0]
        assert G.device == self.device
        return (z[:, :1] + ys.argmax(-1, keepdim=True).float()).reshape(-1, 1, 1, 1)

    def _score_trial(self, x, input_gradient, label, indices="def"):
        assert x.shape[0] == 1 and input_gradient == ["grad"] and indices == "img_idx" and not label.requires_grad
        self.calls.append(float(label))
        return (x.reshape(()) - label.reshape(())).abs()


def test_tci4_screen_init():
    k = 30                                             # > chunk (25): two generator chunks
    rec = _Rec(k)
    z = [torch.zeros(1, 4), torch.full((1, 4), 1.0, requires_grad=True)]
    texts = [torch.tensor(7.0), torch.tensor(8.0, requires_grad=True)]   # both restarts want image value 7 / 8
    ys, rep = CI.screen_init(rec, z, texts, "img_idx")
    # restart 0: class 7 (0 + 7 = 7); restart 1: class 7 too (1 + 7 = 8) but taken -> next best: 6 or 8 (cost 1) -> 6
    assert rep["classes"] == [7, 6] and rep["cost"] == [0.0, 1.0] and rep["n_classes"] == k
    assert len(rec.calls) == 2 * k
    for y, c in zip(ys, rep["classes"]):
        assert y.shape == (1, k) and y.argmax().item() == c and not y.requires_grad
        assert torch.softmax(y, -1)[0, c].item() == pytest.approx(0.5, abs=1e-6)
    assert rep["top5"][1][0] == 7


def test_tci4_layer0_record():
    p = torch.tensor([[0.1, 0.7, 0.2]])
    assert CI.layer0_record(p) == {"end_class": 1, "end_prob": 0.7}


def test_tci5_config():
    from src.config import compose_attack, to_legacy, validate_legacy_cfg
    for preset in ("cxgia", "gifd", "gifd_mmgia", "cwf", "cwsf"):
        flat, _ = to_legacy(compose_attack([f"attack={preset}", "targets=coco_mm", "model=fedcola_d6"]))
        assert flat["generative_model"] == "BigGAN" and flat["init_ys"] == "optim", preset
        assert (flat["ys_screen"], flat["ys_screen_prob"], flat["ys_lr"], flat["ys_tau_end"]) == (True, 0.5, 0.1, 1.0)
        validate_legacy_cfg(flat)
    flat, _ = to_legacy(compose_attack(["experiment=golden_G1"]))
    assert flat.get("ys_screen", False) is False and flat.get("ys_tau_end", 1.0) == 1.0
    good, _ = to_legacy(compose_attack(["attack=cxgia", "targets=coco_mm", "model=fedcola_d6"]))
    for bad, msg in (({"ys_screen": "yes"}, "ys_screen"), ({"ys_screen_prob": 1.0}, "ys_screen_prob"),
                     ({"ys_lr": -1}, "ys_lr"), ({"ys_tau_end": 0}, "ys_tau_end"), ({"ys_tau_end": 2.0}, "ys_tau_end"),
                     ({"init_ys": "rand"}, "init_ys=optim only")):
        with pytest.raises(ValueError, match=msg):
            validate_legacy_cfg({**good, **bad})
