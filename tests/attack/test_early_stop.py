"""B38: per-optimiser early stopping (src/attack/early_stop.py), its config switch and validation.

The loop wiring (src/attack/joint.py) is checked by real runs: `early_stop: trace` must reproduce `none` exactly
(captures/phase2/b38_*), and the golden set stays identical with the legacy pin `early_stop: 'none'`.
"""
import math

import pytest
import torch

from inversefed.reconstruction_algorithms import DEFAULT_CONFIG
from src.attack.constants import EARLY_STOP_MODES, LEGACY_PINS
from src.attack.early_stop import EarlyStopRun, StopMonitor, converged_entry, new_run
from src.config.validate import validate_legacy_cfg

CFG = dict(early_stop="stop", early_stop_conf_img=0.9, early_stop_conf_txt=0.99, early_stop_patience=3,
           early_stop_window=4, early_stop_delta=0.01, joint_shared_recon=True)


def test_b38a_convergence_needs_p_consecutive_steps():
    m = StopMonitor(theta=0.9, patience=3, window=100, delta=0.01)
    seen = [m.update(1.0, c)[0] for c in (0.95, 0.95, 0.5, 0.95, 0.95, 0.95, 0.99)]
    assert seen == [False, False, False, False, False, True, False]   # the run of 3 restarts after the 0.5
    assert m.conv_step == 5


def test_b38b_plateau_on_running_best_over_window():
    m = StopMonitor(theta=2.0, patience=1, window=3, delta=0.01)
    # improving 10 % per step: no plateau; then flat: plateau once the window holds 3 flat steps
    losses = [1.0, 0.9, 0.81, 0.729, 0.729, 0.729, 0.729]
    flags = [m.update(x, None)[1] for x in losses]
    assert flags == [False, False, False, False, False, False, True]
    # a noisy loss whose BEST does not move also plateaus (the rule uses the running best)
    m = StopMonitor(theta=2.0, patience=1, window=3, delta=0.01)
    flags = [m.update(x, None)[1] for x in [1.0, 0.5, 2.0, 0.6, 3.0]]
    assert flags == [False, False, False, False, True]


def test_b38c_new_segment_restarts_window_nan_never_plateaus_early():
    m = StopMonitor(theta=2.0, patience=1, window=2, delta=0.01)
    assert [m.update(1.0, None)[1] for _ in range(3)] == [False, False, True]
    m.new_segment(1)
    assert [m.update(5.0, None)[1] for _ in range(3)] == [False, False, True]
    assert m.segment == 1 and m.steps == 6
    m = StopMonitor(theta=2.0, patience=1, window=2, delta=0.01)
    assert [m.update(math.nan, None)[1] for _ in range(4)] == [False] * 4   # no finite best yet


def test_b38d_stop_records_step_and_reason_once():
    m = StopMonitor(theta=0.5, patience=1, window=10, delta=0.0, keep_trace=True)
    for _ in range(4):
        m.update(1.0, 0.1)
    m.stop("plateau")
    m.stop("budget")
    r = m.report()
    assert (r["steps_run"], r["stop_step"], r["stop_reason"], r["conv_step"]) == (4, 3, "plateau", None)
    assert r["trace"][0] == [0, 0, 1.0, 0.1] and len(r["trace"]) == 4


def test_b38e_modes_pin_and_new_run():
    assert EARLY_STOP_MODES == ("none", "trace", "stop")
    assert LEGACY_PINS["early_stop"] == "none"
    assert new_run({"early_stop": "none"}, 2) is None
    assert new_run({}, 2) is None                         # a config without the key = pre-B38
    run = new_run(CFG, 2)
    assert isinstance(run, EarlyStopRun) and run.stops and len(run.mon) == 2
    assert run.mon[0]["img"].theta == 0.9 and run.mon[0]["txt"].theta == 0.99
    assert run.mon[0]["img"].trace is None and new_run({**CFG, "early_stop": "trace"}, 1).mon[0]["txt"].trace == []
    with pytest.raises(ValueError, match="B38"):
        new_run({**CFG, "early_stop": "on"}, 1)
    with pytest.raises(ValueError, match="joint_shared_recon"):
        new_run({**CFG, "joint_shared_recon": False}, 1)


class _Rec:
    """Stands in for the reconstructor: `_es_obs` from the closure, `_score_trial` = sum of the image tensor."""
    input_data = None

    def __init__(self):
        self._es_obs = None

    def _score_trial(self, x, _input, label, indices=None):
        return float(x.sum()) if "img" in indices else float(label.sum())


def test_b38f_observe_snapshots_on_convergence_only():
    run, rec = new_run(CFG, 1), _Rec()
    calls = []

    def snap():
        calls.append(1)
        return torch.ones(1)

    for c in (0.95, 0.95, 0.95, 0.95):
        rec._es_obs = (1.0, c, 0.0)
        run.observe(rec, 0, "img", snap)
    assert calls == [1] and run.mon[0]["img"].conv_step == 2 and run.snap[0]["img"] is not None
    assert run.snap[0]["txt"] is None


def test_b38g_converged_entry_picks_among_converged_restarts():
    run, rec = new_run(CFG, 3), _Rec()
    assert converged_entry(rec, run, "x", [], [], "img", "txt") is None   # nothing converged: no entry
    final_img = [torch.full((1,), 9.0) for _ in range(3)]
    final_txt = [torch.full((1,), 7.0) for _ in range(3)]
    run.snap[1]["img"] = torch.full((1,), 5.0)
    run.snap[2]["img"] = torch.full((1,), 3.0)
    name, img, stats, txt = converged_entry(rec, run, "es_converged", final_img, final_txt,
                                            "fedcola_img_block_img_emb", "fedcola_txt_block_txt_emb")
    assert name == "es_converged" and float(img) == 3.0   # restart 2's snapshot (restart 0 never converged)
    assert float(txt) == 7.0                              # no text converged: the final text
    assert stats["opt"] == 3.0 + 7.0


@pytest.mark.parametrize("bad", [{"early_stop": "on"}, {"early_stop": True}, {"early_stop_conf_img": 1.5},
                                 {"early_stop_conf_txt": -0.1}, {"early_stop_delta": -1},
                                 {"early_stop_patience": 0}, {"early_stop_window": 2.5},
                                 {"early_stop_window": True}])
def test_b38h_validate_rejects(bad):
    with pytest.raises(ValueError, match="B38"):
        validate_legacy_cfg({"optim": "joint", **bad})


def test_b38i_validate_accepts_defaults_and_pin():
    for mode in EARLY_STOP_MODES:
        validate_legacy_cfg({"optim": "joint", **CFG, "early_stop": mode})


def test_b38j_image_plateau_switch():
    """Owner 2026-12-08 (step-3 run b38_log): by default only the text stops at its plateau; the image runs its
    budget and its plateau is only logged. early_stop_img_plateau=True restores the image stop rules."""
    run = new_run(CFG, 1)                                 # CFG has no early_stop_img_plateau: the default, False
    assert run.params["img_plateau"] is False
    assert run.stops_on("txt") and not run.stops_on("img")
    assert run.idle_action("img") == "logged only (image runs its budget)"
    on = new_run({**CFG, "early_stop_img_plateau": True}, 1)
    assert on.stops_on("img") and on.stops_on("txt")
    tr = new_run({**CFG, "early_stop": "trace", "early_stop_img_plateau": True}, 1)
    assert not tr.stops_on("img") and not tr.stops_on("txt") and tr.idle_action("img") == "trace only"
    assert DEFAULT_CONFIG["early_stop_img_plateau"] is False
    with pytest.raises(ValueError, match="true or false"):
        validate_legacy_cfg({"optim": "joint", "early_stop_img_plateau": "false"})


def test_b38k_gan_text_waits_for_the_image():
    """Owner 2026-12-08 (step 4, b38_cmp): on the GAN path the text may stop only once the image search has ended
    (a frozen text left a residual the image had to match); GAN-free text stops as before."""
    run = new_run(CFG, 1)                                 # CFG has no early_stop_gan_txt_plateau: the default, False
    assert run.params["gan_txt_plateau"] is False
    assert run.stops_on("txt")                            # GAN-free, or GAN after the image search ended
    assert not run.stops_on("txt", gan_image_moving=True)
    assert run.idle_action("txt") == "logged only (the image still moves)"
    assert new_run({**CFG, "early_stop_gan_txt_plateau": True}, 1).stops_on("txt", gan_image_moving=True)
    assert not new_run({**CFG, "early_stop": "trace"}, 1).stops_on("txt")
    assert DEFAULT_CONFIG["early_stop_gan_txt_plateau"] is False
    with pytest.raises(ValueError, match="true or false"):
        validate_legacy_cfg({"optim": "joint", "early_stop_gan_txt_plateau": 1})
