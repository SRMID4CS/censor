"""T9: the paper-facing presets (attack=ig|ig_mmgia|gifd|gifd_mmgia|cwf|cwsf|cxgia|msgi) express what the paper and
USAGE.md §1 say, and compared methods share targets and components (docs/EXPERIMENTS_v1.md §5).

Values the paper states are checked against it (docs/main.tex line numbers in the asserts); values it does not state are
inherited from the committed floors and only checked for consistency across methods.
"""
from __future__ import annotations

import itertools

import pytest

from src.config import compose_attack, to_legacy, validate_legacy_cfg, variant_of

MM_TARGETS = ("cifar100_mm", "coco_mm", "flickr30k_mm")
MODELS = ("fedcola_d6", "fedcola_d12")
ATTACKS = ("ig", "ig_mmgia", "gifd", "gifd_mmgia", "cwf", "cwsf", "cxgia", "msgi")
IG_BUDGET = ["attack.budget.img_max_iterations=13000", "attack.budget.txt_max_iterations=13000"]
# USAGE.md §1: (img_recon_method, CLIP_fused_loss, CLIP_confidence_loss, CLIP_confidence_schedule); "L" = the image-side
# lambda_cross^(0) every CLIP method shares (attack.clip_lambda_img, configs/attack/phase2_defaults.yaml; ledger B01/B37)
SWITCHES = {"ig": ("GAN_free", -1, -1, False), "ig_mmgia": ("GAN_free", "L", -1, False),
            "msgi": ("GAN_free", -1, -1, False),
            "gifd": ("GAN_based", -1, -1, False), "gifd_mmgia": ("GAN_based", "L", -1, False),
            "cwf": ("GAN_based", -1, "L", False), "cwsf": ("GAN_based", -1, "L", "global_min"),
            "cxgia": ("GAN_based", -1, "L", "global_min")}
# Phase 2: every paper preset runs the fixed behaviour (configs/attack/phase2_defaults.yaml)
PHASE2 = {"set_seed": 0, "deterministic": True, "CLIP_grad_mode": "full", "joint_shared_recon": True,
          "CLIP_lambda_txt": 0.01,                                         # B37: text side 0.01 (image side 0.1)
          "norm_from_victim": True, "metrics_pixel_space": True,           # B02, B03
          "text_metrics": "clean", "text_convergence": "reported"}         # B16, B40
# Owner 2026-12-18 (B37 / X02): the final CXGIA's text side is 0.001 with clip_txt_gate conf; the baselines stay as published
CXGIA_TXT = {"cxgia": 0.001}


def _flat(attack, targets="cifar100_mm", model="fedcola_d6", extra=()):
    ov = [f"attack={attack}", f"targets={targets}", f"model={model}", *extra]
    if attack in ("ig", "ig_mmgia"):
        ov += IG_BUDGET
    cfg = compose_attack(ov)
    flat, argv = to_legacy(cfg)
    return cfg, flat, argv


@pytest.mark.parametrize("attack,targets,model", list(itertools.product(ATTACKS, MM_TARGETS, MODELS)))
def test_t9_every_paper_combination_composes_and_validates(attack, targets, model):
    cfg, flat, argv = _flat(attack, targets, model)
    validate_legacy_cfg(flat)
    assert variant_of(cfg) == "joint"
    assert flat["num_images"] == 1 and flat["num_exp"] == 10           # batch size 1, 10 samples (l.935)
    assert flat["exp_name"] == f"{attack}_{targets}_{model}"
    lam = cfg.attack.clip_lambda_img
    assert lam == 0.1                                                       # B37 owner decision 2026-12-04
    sw = tuple(lam if v == "L" else v for v in SWITCHES[attack])
    assert (flat["img_recon_method"], flat["CLIP_fused_loss"], flat["CLIP_confidence_loss"],
            flat["CLIP_confidence_schedule"]) == sw
    want = dict(PHASE2, CLIP_lambda_txt=CXGIA_TXT[attack]) if attack in CXGIA_TXT else PHASE2
    assert {k: flat.get(k) for k in PHASE2} == want
    assert flat.get("clip_txt_gate") == ("conf" if attack in CXGIA_TXT else None)   # owner 2026-12-18 (B37 / X02)
    if flat["img_recon_method"] == "GAN_based":
        assert flat["project"] is True                                      # B36: GIFD/ILO projection on (owner 2026-12-04)
    moved = _flat(attack, targets, model, extra=["attack.clip_lambda_img=0.5", "attack.clip_lambda_txt=same"])[1]
    assert moved["CLIP_fused_loss" if SWITCHES[attack][1] == "L" else "CLIP_confidence_loss"] == (
        0.5 if "L" in SWITCHES[attack] else -1)                             # one knob per side moves every CLIP method
    assert moved["CLIP_lambda_txt"] == "same"


@pytest.mark.parametrize("targets", MM_TARGETS)
def test_t9_gan_budgets_uniform(targets):
    """D2 / F8 (owner 2026-12-10): DCBA is dropped; every GAN preset, cxgia included, runs GIFD's [1000]*13."""
    for attack in ("gifd", "gifd_mmgia", "cwf", "cwsf", "cxgia"):
        assert _flat(attack, targets)[1]["steps"] == [1000] * 13            # conventional GIFD, l.1245
    cx, cw = _flat("cxgia", targets)[1], _flat("cwsf", targets)[1]   # cxgia = cwsf + the 2026-12-18 text-side change
    skip = {"exp_name", "CLIP_lambda_txt", "clip_txt_gate"}
    assert {k: v for k, v in cx.items() if k not in skip} == {k: v for k, v in cw.items() if k not in skip}


def test_t9_msgi_budget_is_the_paper_prestudy():
    flat = _flat("msgi")[1]
    assert (flat["img_max_iterations"], flat["txt_max_iterations"]) == (5000, 1000)   # l.974


@pytest.mark.parametrize("targets", MM_TARGETS)
def test_t9_compared_methods_attack_the_same_targets(targets):
    keys = ("dataset", "model", "target_id", "target_id_increment", "num_exp", "unrelated_target_offset")
    rows = {a: tuple(_flat(a, targets)[1][k] for k in keys) for a in ATTACKS}
    assert len(set(rows.values())) == 1, rows


SHARED = ("restarts", "cost_fn", "total_variation", "patch_prior", "num_images", "init", "init_text", "weights",
          "txt_lr", "txt_indices", "img_indices", "train_epochs", "defense_method",
          "set_seed", "deterministic", "CLIP_grad_mode", "CLIP_text_tau", "joint_shared_recon")   # Phase 2: B32 same victim


@pytest.mark.parametrize("model", MODELS)
def test_t9_compared_methods_share_components_and_victim(model):
    """docs/EXPERIMENTS_v1.md §5: victim, --pretrained, seq_len, matching objective, TV / patch weights, restarts identical."""
    rows, argvs = {}, set()
    for a in ATTACKS:
        _, flat, argv = _flat(a, "coco_mm", model)
        rows[a] = tuple(flat[k] for k in SHARED)
        argvs.add(tuple(argv))
    assert len(set(rows.values())) == 1, {a: dict(zip(SHARED, r)) for a, r in rows.items()}
    assert len(argvs) == 1                                                  # identical FedCola CLI (victim, seq_len, ...)
    # the text-side CLIP weight: one value for every method except the final CXGIA (owner 2026-12-18, B37 / X02)
    lam_txt = {a: _flat(a, "coco_mm", model)[1]["CLIP_lambda_txt"] for a in ATTACKS}
    assert {a: v for a, v in lam_txt.items() if a not in CXGIA_TXT} == {a: 0.01 for a in ATTACKS if a not in CXGIA_TXT}
    assert all(lam_txt[a] == v for a, v in CXGIA_TXT.items())


def test_t9_image_norm_is_shared_across_methods():
    """Owner 2026-12-07 (ledger B12): the image-norm prior is off (0) for every paper method (phase2_defaults.yaml);
    the committed floors (1e-06 GIFD-type, 0 IG) stay for the golden / floor presets."""
    assert {_flat(a)[1]["image_norm"] for a in ATTACKS} == {0}
