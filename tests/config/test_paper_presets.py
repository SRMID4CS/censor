"""T9: the paper-facing presets (attack=ig|ig_mmgia|gifd|gifd_mmgia|cwf|cwsf|cxgia|msgi) express what the paper and
USAGE.md §1 say, and compared methods share targets and components (EXPERIMENTS.md §5).

Values the paper states are checked against it (docs/main.tex line numbers in the asserts); values it does not state are
inherited from the committed floors and only checked for consistency across methods.
"""
from __future__ import annotations

import itertools

import pytest

from src.config import compose_attack, gaussian_steps, to_legacy, validate_legacy_cfg, variant_of

MM_TARGETS = ("cifar100_mm", "coco_mm", "flickr30k_mm")
MODELS = ("fedcola_d6", "fedcola_d12")
ATTACKS = ("ig", "ig_mmgia", "gifd", "gifd_mmgia", "cwf", "cwsf", "cxgia", "msgi")
IG_BUDGET = ["attack.budget.img_max_iterations=13000", "attack.budget.txt_max_iterations=13000"]
PAPER_PEAK = {"cifar100_mm": 13, "coco_mm": 7, "flickr30k_mm": 7}           # main.tex l.1267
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
    assert {k: flat.get(k) for k in PHASE2} == PHASE2
    if flat["img_recon_method"] == "GAN_based":
        assert flat["project"] is True                                      # B36: GIFD/ILO projection on (owner 2026-12-04)
    moved = _flat(attack, targets, model, extra=["attack.clip_lambda_img=0.5", "attack.clip_lambda_txt=same"])[1]
    assert moved["CLIP_fused_loss" if SWITCHES[attack][1] == "L" else "CLIP_confidence_loss"] == (
        0.5 if "L" in SWITCHES[attack] else -1)                             # one knob per side moves every CLIP method
    assert moved["CLIP_lambda_txt"] == "same"


@pytest.mark.parametrize("targets", MM_TARGETS)
def test_t9_dcba_budgets(targets):
    for attack in ("gifd", "gifd_mmgia", "cwf", "cwsf"):
        assert _flat(attack, targets)[1]["steps"] == [1000] * 13            # conventional GIFD, l.1245
    cx = _flat("cxgia", targets)[1]["steps"]
    assert cx == gaussian_steps(13000, PAPER_PEAK[targets], 5, 13)         # Eq. dcba-exp, l_p l.1267, sigma l.1306
    assert abs(sum(cx) - 13000) <= 13                                       # same i_total (rounding only)
    for peak in (1, 7, 13):                                                 # ablation D1 is one override away
        assert _flat("cxgia", targets, extra=[f"attack.flat.dcba.peak_layer={peak}"])[1]["steps"] == \
            gaussian_steps(13000, peak, 5, 13)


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
          "set_seed", "deterministic", "CLIP_grad_mode", "CLIP_text_tau", "joint_shared_recon", "CLIP_lambda_txt")   # Phase 2: B32 same victim


@pytest.mark.parametrize("model", MODELS)
def test_t9_compared_methods_share_components_and_victim(model):
    """EXPERIMENTS.md §5: victim, --pretrained, seq_len, matching objective, TV / patch weights, restarts identical."""
    rows, argvs = {}, set()
    for a in ATTACKS:
        _, flat, argv = _flat(a, "coco_mm", model)
        rows[a] = tuple(flat[k] for k in SHARED)
        argvs.add(tuple(argv))
    assert len(set(rows.values())) == 1, {a: dict(zip(SHARED, r)) for a, r in rows.items()}
    assert len(argvs) == 1                                                  # identical FedCola CLI (victim, seq_len, ...)


def test_t9_image_norm_is_shared_across_methods():
    """Owner 2026-12-07 (ledger B12): the image-norm prior is off (0) for every paper method (phase2_defaults.yaml);
    the committed floors (1e-06 GIFD-type, 0 IG) stay for the golden / floor presets."""
    assert {_flat(a)[1]["image_norm"] for a in ATTACKS} == {0}
