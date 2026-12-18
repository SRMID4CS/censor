"""clip_txt_gate (owner 2026-12-18, after X02 / B37): the text-side CWSF term is switched off, latched per restart,
once C_txt >= early_stop_conf_txt.

TG-a  none: never gated, whatever C_txt
TG-b  conf: off below theta, on at theta, stays on when C_txt falls again (latch)
TG-c  the latch is per restart (ctx[3]); no ctx = restart 0
TG-d  an unknown value raises (closure and validator)
TG-e  presets: cxgia / ig_cxgia carry the change; the baselines (as published) and cwsf do not
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from src.attack.closure import ClosureMixin
from src.config import validate_legacy_cfg

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "exp"))
import common  # noqa: E402


class _R(ClosureMixin):
    def __init__(self, gate):
        self.config = {"clip_txt_gate": gate, "early_stop_conf_txt": 0.995}


def _ctx(t, restart):
    return (t, 1000, 0, restart)


def test_tg_a_none_never_gates():
    r = _R("none")
    for c in (0.5, 0.995, 1.0):
        r.confidence_txt = c
        assert r._clip_txt_gated(_ctx(1, 0)) is False


def test_tg_b_conf_latches():
    r = _R("conf")
    seq = [(0.78, False), (0.9949, False), (0.995, True), (0.90, True), (0.5, True)]
    for t, (c, want) in enumerate(seq):
        r.confidence_txt = c
        assert r._clip_txt_gated(_ctx(t, 0)) is want


def test_tg_c_per_restart():
    r = _R("conf")
    r.confidence_txt = 0.999
    assert r._clip_txt_gated(_ctx(5, 1)) is True
    r.confidence_txt = 0.7
    assert r._clip_txt_gated(_ctx(5, 0)) is False      # restart 0 has not converged
    assert r._clip_txt_gated(_ctx(6, 1)) is True       # restart 1 stays off
    assert r._clip_txt_gated(None) is False            # no ctx = restart 0


def test_tg_d_unknown_raises():
    r = _R("sometimes")
    r.confidence_txt = 1.0
    with pytest.raises(ValueError, match="clip_txt_gate"):
        r._clip_txt_gated(_ctx(0, 0))
    flat = common.resolve(["attack=cxgia", "targets=coco_mm", "model=fedcola_d6"])[0]
    validate_legacy_cfg(dict(flat))
    with pytest.raises(ValueError, match="clip_txt_gate"):
        validate_legacy_cfg(dict(flat, clip_txt_gate="sometimes"))


@pytest.mark.parametrize("attack,lam_txt,gate", [("cxgia", 0.001, "conf"), ("ig_cxgia", 0.001, "conf"),
                                                 ("cwsf", 0.01, None), ("gifd_mmgia", 0.01, None),
                                                 ("ig_mmgia", 0.01, None), ("gifd", 0.01, None), ("ig", 0.01, None)])
def test_tg_e_presets(attack, lam_txt, gate):
    ov = [f"attack={attack}", "targets=coco_mm", "model=fedcola_d6"]
    flat = common.resolve(ov + common.budget_overrides("calibrated", ov))[0]
    assert flat["CLIP_lambda_txt"] == lam_txt
    assert flat.get("clip_txt_gate") == gate
    if attack in ("cxgia", "ig_cxgia", "cwsf"):
        assert flat["clip_schedule"] == "exp_conf" and flat["CLIP_confidence_schedule"] == "global_min"
