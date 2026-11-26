"""T5: the adapter and validator fail loudly on bad config, rather than dying mid-run (B31 failure class)."""
from __future__ import annotations

import pytest
from omegaconf import OmegaConf

from src.config import to_legacy, validate_legacy_cfg


def test_t5_override_unknown_key_raises():
    cfg = OmegaConf.create({"legacy_base": "configs_joint_biggan_fedcola_cifar100_mm_img_txt",
                            "override": {"not_a_real_key": 1}, "_meta": {}})
    with pytest.raises(KeyError, match="not_a_real_key"):
        to_legacy(cfg)


def test_t5_add_prefix_adds_absent_key():
    cfg = OmegaConf.create({"legacy_base": "configs_gan_free_fedcola_cifar100_img",
                            "override": {"_add_skip_model_training": True}, "_meta": {}})
    flat, _ = to_legacy(cfg)
    assert flat["skip_model_training"] is True


def test_t5_dcba_block_becomes_steps():
    cfg = OmegaConf.create({"legacy_base": "configs_joint_biggan_fedcola_cifar100_mm_img_txt",
                            "override": {"dcba": {"mode": "uniform", "total": 26}}, "_meta": {}})
    flat, _ = to_legacy(cfg)
    assert flat["steps"] == [2] * 13


def test_t5_validate_rejects_unknown_optim():
    with pytest.raises(ValueError, match="optim"):
        validate_legacy_cfg({"optim": "nonsense"})


def test_t5_validate_requires_nonempty_steps_for_gan_based():
    with pytest.raises(ValueError, match="steps"):
        validate_legacy_cfg({"optim": "GAN_based", "gifd": True, "steps": [], "lr_io": []})


def test_t5_validate_accepts_gan_free_without_reconstructor_keys():
    # GAN-free needs no steps/num_sample (backfilled by the reconstructor's _validate_config).
    assert validate_legacy_cfg({"optim": "GAN_free", "gifd": False}) is not None
