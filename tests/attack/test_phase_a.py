"""prep_experiments Phase A fixes (owner 2026-12-10; docs/reviews/prep_phaseA_REPORT.md).

TA-B53a  the GradViT patch prior equals Eq. 8 written out; 'squared' is the pre-fix function itself
TA-B53b  its gradient is finite on a flat image and has norm ~sqrt(2 * #boundaries) whatever the jump size
TA-B53c  an unknown form raises (closure and validator)
TA-B46   the CLIP side comes from the caller (def / list subsets), the legacy rule only when no side is given
TA-B52   the run loop switches the patch prior off for a victim without patches (pin false keeps it), logs it
TA-V4    the true-gradient fingerprint is deterministic, value-sensitive and carries the l2 norm
TA-pins  the two new keys are pinned in LEGACY_PINS and set to the new values by the paper presets
"""
from __future__ import annotations

import logging

import pytest
import torch

from src.attack import priors
from src.attack.closure import clip_side_weight, closure_side
from src.attack.constants import LEGACY_PINS

LOG = logging.getLogger("test")


def _manual_gradvit(x, P):
    N, C, H, W = x.shape
    rows = sum(torch.sqrt(((x[:, :, k, :] - x[:, :, k - 1, :]) ** 2).sum()) for k in range(P, H, P))
    cols = sum(torch.sqrt(((x[:, :, :, k] - x[:, :, :, k - 1]) ** 2).sum()) for k in range(P, W, P))
    return rows + cols


@pytest.mark.parametrize("P", [8, 16, 32])
def test_ta_b53a_gradvit_matches_eq8_and_squared_is_prefix(P):
    x = torch.randn(1, 3, 224, 224, generator=torch.Generator().manual_seed(P))
    assert torch.allclose(priors.patch_prior(x, P, "gradvit"), _manual_gradvit(x, P), rtol=1e-5)
    assert torch.equal(priors.patch_prior(x, P, "squared"), priors.patch_prior_loss(x, patch_size=P))


def test_ta_b53b_gradient_finite_and_scale_free():
    flat = torch.zeros(1, 3, 224, 224, requires_grad=True)
    g0, = torch.autograd.grad(priors.patch_prior(flat, 16, "gradvit"), flat)
    assert torch.isfinite(g0).all()
    norms = []
    for scale in (0.01, 1.0, 100.0):
        x = (scale * torch.randn(1, 3, 224, 224, generator=torch.Generator().manual_seed(0))).requires_grad_()
        g, = torch.autograd.grad(priors.patch_prior(x, 16, "gradvit"), x)
        norms.append(g.norm().item())
    n_boundaries = 2 * (224 // 16 - 1)                       # 13 rows + 13 columns
    assert max(norms) / min(norms) < 1.001                   # independent of the jump size
    assert abs(norms[0] - (2 * n_boundaries) ** 0.5) / (2 * n_boundaries) ** 0.5 < 0.05


def test_ta_b53c_unknown_form_raises():
    with pytest.raises(ValueError, match="B53"):
        priors.patch_prior(torch.zeros(1, 3, 32, 32), 16, "l1")
    from src.config.validate import validate_legacy_cfg
    from tests.config.test_paper_presets import ATTACKS, _flat
    base = _flat(ATTACKS[0])[1]
    validate_legacy_cfg(dict(base))                                       # the preset itself is valid
    with pytest.raises(ValueError, match="B53"):
        validate_legacy_cfg({**base, "patch_prior_form": "l1"})
    with pytest.raises(ValueError, match="B52"):
        validate_legacy_cfg({**base, "patch_prior_vit_only": "false"})


def test_ta_b46_side_from_caller():
    assert closure_side("fedcola_img_block_img_emb") == "img"          # legacy rule, unchanged
    assert closure_side("fedcola_txt_block_txt_emb") == "txt"
    assert closure_side("def") == "txt"                                  # the B46 bug when no side is passed
    assert closure_side("def", "img") == "img"
    assert closure_side([0, 3, 5], "img") == "img"                       # list subsets (programmatic MSGI)
    assert closure_side([0, 3, 5], "txt") == "txt"
    with pytest.raises(ValueError, match="B46"):
        closure_side("def", "img_txt")
    cfg = {"CLIP_lambda_txt": 0.01}
    assert clip_side_weight(cfg, "def", 0.1, "img") == 0.1
    assert clip_side_weight(cfg, [1, 2], 0.1, "txt") == 0.01
    assert clip_side_weight(cfg, "def", 0.1) == 0.01                     # legacy call: old rule


def _victim(img):
    from tests.attack.test_resolve_and_gates import _victim as v
    return v(img=img)


@pytest.mark.parametrize("img,vit_only,expect", [("resnet", True, 0), ("resnet", False, 1e-5),
                                                 ("vit", True, 1e-5), (None, True, 1e-5)])
def test_ta_b52_gate(img, vit_only, expect, caplog):
    from src.pipeline.attack_run import gate_patch_prior
    cfg = {"patch_prior": 1e-5, "patch_prior_vit_only": vit_only}
    with caplog.at_level(logging.INFO, logger="test"):
        gate_patch_prior(_victim(img), cfg, LOG)
    assert cfg["patch_prior"] == expect
    assert ("B52" in caplog.text) == (expect == 0)


def test_ta_v4_fingerprint():
    from src.pipeline.attack_run import true_gradient_fingerprint
    g = [torch.randn(4, 3, generator=torch.Generator().manual_seed(0)), torch.zeros(5)]
    a, b = true_gradient_fingerprint(g), true_gradient_fingerprint([t.clone() for t in g])
    assert a == b and len(a[0]) == 64
    assert abs(a[1] - torch.cat([t.flatten() for t in g]).norm().item()) < 1e-5
    g2 = [g[0].clone(), g[1].clone()]
    g2[0][0, 0] += 1e-6
    assert true_gradient_fingerprint(g2)[0] != a[0]


def test_ta_pins_and_presets():
    assert LEGACY_PINS["patch_prior_form"] == "squared" and LEGACY_PINS["patch_prior_vit_only"] is False
    from tests.config.test_paper_presets import ATTACKS, _flat
    for a in ATTACKS:
        flat = _flat(a)[1]
        assert flat["patch_prior_form"] == "gradvit" and flat["patch_prior_vit_only"] is True, a
