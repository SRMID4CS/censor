"""T8: the clean groups reproduce every committed flat YAML they were derived from (Phase-1 step 7).

For each configs/experiment/floor/<stem>.yaml:  to_legacy(compose(experiment=floor/<stem>)) == configs_<stem>.yml
except (a) the path keys owned by paths= (output_dir, model_load_dir: the floors hardcode /home/ubuntu/...), and
(b) for the stale unimodal floors, exactly the documented keys they lack (ledger B31), which the groups carry with the
values the golden presets had to add. Nothing else may differ, in either direction.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.config import compose_attack, to_legacy, validate_legacy_cfg, variant_of
from src.config.legacy import load_floor

FLOORS = sorted(p.stem for p in (Path(__file__).resolve().parents[2] / "configs" / "experiment" / "floor").glob("*.yaml"))
PATH_KEYS = {"output_dir", "model_load_dir"}
B31_ADDED = {
    "biggan_fedcola_cifar100_img": {"skip_model_training": True},
    "gan_free_fedcola_cifar100_img": {"CLIP_loss": -1, "stop_at_text_perf_match": False, "skip_model_training": True},
    "gan_free_fedcola_coco_txt": {"CLIP_loss": -1, "patch_prior": -1, "init_ys": "rand",
                                  "stop_at_text_perf_match": False, "skip_model_training": True},
}
EXPECTED_VARIANT = {"biggan_fedcola_cifar100_img": "mm", "gan_free_fedcola_cifar100_img": "mm",
                    "gan_free_fedcola_coco_txt": "mm"}


def test_t8_every_floor_preset_is_present():
    assert len(FLOORS) == 9, FLOORS


@pytest.mark.parametrize("stem", FLOORS)
def test_t8_groups_reproduce_floor(stem):
    cfg = compose_attack([f"experiment=floor/{stem}"])
    flat, _ = to_legacy(cfg)
    want = load_floor(f"configs_{stem}")
    added = B31_ADDED.get(stem, {})
    assert set(flat) - set(want) == set(added), "keys the groups add beyond the floor"
    assert set(want) - set(flat) == set(), "floor keys the groups lost"
    diff = {k: (want[k], flat[k]) for k in want if k not in PATH_KEYS and want[k] != flat[k]}
    assert diff == {}
    assert {k: flat[k] for k in added} == added
    for k in want:                                     # equal AND same type (1e-06 float vs '1e-06' str, None vs 'None')
        assert type(want[k]) is type(flat[k]) or k in PATH_KEYS, (k, type(want[k]), type(flat[k]))
    assert variant_of(cfg) == EXPECTED_VARIANT.get(stem, "joint")
    validate_legacy_cfg(flat)


def test_t8_default_composition_runs_through_the_adapter():
    flat, argv = to_legacy(compose_attack([]))
    validate_legacy_cfg(flat)
    assert flat["exp_name"] == "gifd_mmgia_cifar100_mm_fedcola_d6"
    assert "--model_name" in argv and "--seq_len" in argv and "--data_path" in argv
