"""speed_optimizations Phase 2 keys (docs/reviews/speed_optimizations_PHASE2.md).

TS1  cublas_workspace_pin: true (default) pins CUBLAS_WORKSPACE_CONFIG=:4096:8 as before (an existing value is kept);
     false leaves it unset; every other B33 determinism setting is applied either way
TS2  config: the paper presets turn the pin off and the GAN text plateau stop on (owner 2026-12-11); golden presets
     keep the legacy values; the validator wants booleans
"""
from __future__ import annotations

import logging

import pytest
import torch

from src.pipeline import attack_run


@pytest.fixture
def det_calls(monkeypatch):
    """Record the global torch switches _apply_determinism flips, without flipping them for the other tests."""
    calls = {}
    monkeypatch.setattr(torch, "use_deterministic_algorithms", lambda on, warn_only=False: calls.update(algos=(on, warn_only)))
    for name in ("enable_flash_sdp", "enable_mem_efficient_sdp", "enable_math_sdp"):
        monkeypatch.setattr(torch.backends.cuda, name, lambda on, _n=name: calls.update({_n: on}))
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", torch.backends.cudnn.benchmark)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", torch.backends.cudnn.deterministic)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    return calls


@pytest.mark.parametrize("pin", [True, False, None])
def test_ts1_cublas_workspace_pin(det_calls, pin, monkeypatch):
    import os
    cfg = {"deterministic": True} if pin is None else {"deterministic": True, "cublas_workspace_pin": pin}
    attack_run._apply_determinism(cfg, logging.getLogger("t"))
    expect_pin = pin is not False                                           # absent key = legacy (pinned)
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == (":4096:8" if expect_pin else None)
    assert det_calls["algos"] == (True, True) and det_calls["enable_math_sdp"] is True
    assert det_calls["enable_flash_sdp"] is False and det_calls["enable_mem_efficient_sdp"] is False
    assert torch.backends.cudnn.deterministic is True and torch.backends.cudnn.benchmark is False


def test_ts1_existing_value_kept(det_calls, monkeypatch):
    import os
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    attack_run._apply_determinism({"deterministic": True}, logging.getLogger("t"))
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":16:8"
    attack_run._apply_determinism({"deterministic": True, "cublas_workspace_pin": False}, logging.getLogger("t"))
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":16:8"                 # an explicit user setting is never removed


def test_ts2_config():
    from src.config import compose_attack, to_legacy, validate_legacy_cfg
    budget = ["attack.budget.img_max_iterations=10", "attack.budget.txt_max_iterations=10"]
    for preset in ("cxgia", "gifd", "gifd_mmgia", "ig", "ig_mmgia", "msgi"):
        extra = budget if preset in ("ig", "ig_mmgia") else []
        flat, _ = to_legacy(compose_attack([f"attack={preset}", "targets=coco_mm", "model=fedcola_d6"] + extra))
        assert flat["cublas_workspace_pin"] is False, preset
        assert flat["early_stop_gan_txt_plateau"] is True, preset
    flat, _ = to_legacy(compose_attack(["experiment=golden_G1"]))
    assert flat.get("cublas_workspace_pin", True) is True
    assert flat.get("early_stop_gan_txt_plateau", False) is False
    with pytest.raises(ValueError, match="cublas_workspace_pin"):
        validate_legacy_cfg({**flat, "cublas_workspace_pin": "no"})
