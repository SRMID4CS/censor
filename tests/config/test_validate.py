"""T5: the adapter and validator fail loudly on bad config, rather than dying mid-run (B31 failure class)."""
from __future__ import annotations

import pytest
from omegaconf import OmegaConf

from src.config import compose_attack, to_legacy, validate_legacy_cfg, variant_of


def _cfg(**sections):
    base = {"attack": {"name": "a", "variant": "joint", "flat": {"optim": "joint", "lr": 0.1}},
            "targets": {"name": "t", "flat": {"dataset": "CIFAR100_MM"}}, "override": {}, "_meta": {}}
    base.update(sections)
    return OmegaConf.create(base)


def test_t5_override_unknown_key_raises():
    with pytest.raises(KeyError, match="not_a_real_key"):
        to_legacy(_cfg(override={"not_a_real_key": 1}))


def test_t5_add_prefix_adds_absent_key_and_refuses_existing():
    flat, _ = to_legacy(_cfg(override={"_add_skip_model_training": True}))
    assert flat["skip_model_training"] is True
    with pytest.raises(KeyError, match="already exists"):
        to_legacy(_cfg(override={"_add_lr": 0.5}))


def test_t5_dcba_block_becomes_steps():
    flat, _ = to_legacy(compose_attack(["attack=gifd", "+override.dcba={mode: uniform, total: 26}"]))
    assert flat["steps"] == [2] * 13
    both = _cfg(attack={"name": "a", "variant": "joint",
                        "flat": {"optim": "joint", "steps": [1] * 13, "dcba": {"mode": "uniform", "total": 13}}})
    with pytest.raises(ValueError, match="both `dcba` and `steps`"):
        to_legacy(both)


def test_t5_key_owned_by_two_groups_raises():
    cfg = _cfg(targets={"name": "t", "flat": {"dataset": "X", "lr": 0.5}})
    with pytest.raises(ValueError, match="'lr' is set by both targets and attack"):
        to_legacy(cfg)


def test_t5_cli_flag_set_twice_raises():
    cfg = _cfg(_meta={"cli": {"--seq_len": 10}}, targets={"name": "t", "flat": {}, "cli": {"--seq_len": 20}})
    with pytest.raises(ValueError, match="--seq_len"):
        to_legacy(cfg)


def test_t5_legacy_base_is_refused():
    with pytest.raises(ValueError, match="legacy_base"):
        to_legacy(_cfg(legacy_base="configs_joint_biggan_fedcola_cifar100_mm_img_txt"))


def test_t5_mandatory_value_raises_instead_of_running():
    """attack=ig / ig_mmgia leave the IG budget to the owner (???): composing must fail, not run the floor's 20.

    Regression: a ??? written directly under attack.flat does NOT clear the inherited base value (OmegaConf merge
    keeps the set value), so the run silently used the smoke budget; the budget therefore lives in attack.budget.
    """
    from omegaconf.errors import InterpolationToMissingValueError, MissingMandatoryValue
    for attack in ("ig", "ig_mmgia"):
        with pytest.raises((MissingMandatoryValue, InterpolationToMissingValueError), match="img_max_iterations"):
            to_legacy(compose_attack([f"attack={attack}"]))
        flat, _ = to_legacy(compose_attack([f"attack={attack}", "attack.budget.img_max_iterations=13000",
                                            "attack.budget.txt_max_iterations=13000"]))
        assert (flat["img_max_iterations"], flat["txt_max_iterations"]) == (13000, 13000)
        assert "budget" not in flat


def test_t5_variant_comes_from_the_attack_group():
    assert variant_of(compose_attack(["attack=gifd"])) == "joint"
    assert variant_of(compose_attack(["targets=cifar100_img", "attack=base_img_ganfree"])) == "mm"
    with pytest.raises(ValueError, match="variant"):
        variant_of(_cfg(attack={"name": "a", "variant": "nope", "flat": {}}))


def test_t5_validate_rejects_unknown_optim():
    with pytest.raises(ValueError, match="optim"):
        validate_legacy_cfg({"optim": "nonsense"})


def test_t5_validate_requires_nonempty_steps_for_gan_based():
    with pytest.raises(ValueError, match="steps"):
        validate_legacy_cfg({"optim": "GAN_based", "gifd": True, "steps": [], "lr_io": []})


def test_t5_validate_accepts_gan_free_without_reconstructor_keys():
    # GAN-free needs no steps/num_sample (backfilled by the reconstructor's _validate_config).
    assert validate_legacy_cfg({"optim": "GAN_free", "gifd": False}) is not None
