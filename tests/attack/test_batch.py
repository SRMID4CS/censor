"""F10 (batch > 1, X14) and F11 (trained victims, X15): the pieces that do not need a GPU.

TB-a  class screening for a batch: each restart's images get distinct classes, none shared across restarts
TB-b  batch_rows / layer0_record: unchanged for one image, one row per image for a batch
TB-c  GT matching recovers a known permutation (Hungarian on the LPIPS cost) and per-image metrics follow it
TB-d  the batch gate: the joint batch path passes, everything else with CLIP / BigGAN and num_images > 1 is refused
TB-e  the planner cuts the eval ids into whole batches (job target_id = first id of each batch)
TB-f  victim_state: untrained is a no-op, a checkpoint loads strictly and is recorded with its sha256
TB-g  the trainer's InfoNCE: aligned pairs give a low loss and full in-batch accuracy; shuffled pairs do not
TB-h  result.json text fields for a batch are the mean over its rows
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import pytest
import torch

from src.attack import class_init
from src.attack.gates import assert_batch_size_one, batch_unsupported
from src.pipeline.batch_match import match_to_ground_truth, per_image_metrics

LOG = logging.getLogger("test")
REPO = Path(__file__).resolve().parents[2]


def test_tb_a_assign_classes_batch_distinct():
    g = torch.Generator().manual_seed(0)
    scores = [torch.rand(50, generator=g) for _ in range(4)]
    out = class_init.assign_classes_batch(scores, 3)
    flat = [c for cs in out for c in cs]
    assert [len(cs) for cs in out] == [3, 3, 3, 3] and len(set(flat)) == 12
    assert out[0] == torch.argsort(scores[0], stable=True)[:3].tolist()     # restart 0: its three best, in order
    assert class_init.assign_classes(scores) == [cs[0] for cs in class_init.assign_classes_batch(scores, 1)]


def test_tb_b_rows_and_layer0_record():
    y = torch.rand(1, 10)
    assert class_init.batch_rows(y, 1) is y
    r = class_init.batch_rows(y, 4)
    assert r.shape == (4, 10) and torch.equal(r[2], y[0])
    p = torch.softmax(torch.randn(3, 10), dim=-1)
    rec = class_init.layer0_record(p)
    assert rec["end_class"] == p.argmax(1).tolist() and len(rec["end_prob"]) == 3
    one = class_init.layer0_record(p[:1])
    assert one == {"end_class": int(p[0].argmax()), "end_prob": round(float(p[0].max()), 4)}


def _fake_lpips(a, b, normalize=True):
    return (a - b).pow(2).mean(dim=(1, 2, 3)).view(-1, 1, 1, 1)


def test_tb_c_match_recovers_permutation():
    g = torch.Generator().manual_seed(1)
    gt = torch.rand(5, 3, 16, 16, generator=g)
    perm_true = [3, 0, 4, 1, 2]                       # output row perm_true[j] is a noisy copy of gt j
    out = torch.empty_like(gt)
    for j, r in enumerate(perm_true):
        out[r] = (gt[j] + 0.02 * torch.randn(3, 16, 16, generator=g)).clamp(0, 1)
    perm, cost = match_to_ground_truth(out, gt, _fake_lpips)
    assert perm == perm_true and len(cost) == 5
    pi = per_image_metrics(out[perm], gt, [10, 20, 30, 40, 50], _fake_lpips, _fake_lpips)
    assert [p["target_id"] for p in pi] == [10, 20, 30, 40, 50] and all(p["lpips_vgg"] < 1e-3 for p in pi)
    with pytest.raises(ValueError):
        match_to_ground_truth(out[:4], gt, _fake_lpips)


JOINT = {"num_images": 4, "CLIP_confidence_loss": 0.1, "generative_model": "BigGAN", "optim": "joint",
         "model": "FedCola_IMG_TXT", "CLIP_grad_mode": "full", "init_text": "smart", "unrelated_target_offset": -1}


def test_tb_d_batch_gate():
    assert batch_unsupported(JOINT, "joint") == []
    assert_batch_size_one(JOINT, LOG, "joint")                                  # the batch path
    for bad in ({"CLIP_grad_mode": "legacy"}, {"unrelated_target_offset": 5}, {"init_text": "ground_truth"},
                {"model": "FedCola_IMG"}, {"optim": "GAN_based"}):
        with pytest.raises(ValueError, match="BATCH-SIZE-1"):
            assert_batch_size_one({**JOINT, **bad}, LOG, "joint")
    with pytest.raises(ValueError, match="BATCH-SIZE-1"):
        assert_batch_size_one(JOINT, LOG, "mm")
    with pytest.raises(ValueError, match="BATCH-SIZE-1"):
        assert_batch_size_one(JOINT, LOG)                                       # legacy callers: no variant
    assert_batch_size_one({**JOINT, "num_images": 1, "CLIP_grad_mode": "legacy"}, LOG)   # one pair: as before


def test_tb_e_planner_batches():
    sys.path.insert(0, str(REPO / "scripts" / "exp"))
    import common
    d = {"id": "T", "targets": "eval", "seeds": [0], "fixed": ["model=fedcola_d6"],
         "axes": {"batch": {"b1": [], "b4": ["attack.flat.num_images=4"], "b8": ["attack.flat.num_images=8"]}}}
    jobs = common.expand(d)
    by = {}
    for j in jobs:
        by.setdefault(j["cell"]["batch"], []).append(j["target_id"])
    assert by["b1"] == list(range(10, 201, 10))
    assert by["b4"] == [10, 50, 90, 130, 170] and by["b8"] == [10, 90]


def test_tb_f_victim_state(tmp_path):
    from src.models.victim_state import load_victim_state, sha256_file
    m = torch.nn.Linear(3, 2)
    assert load_victim_state(m, {"dataset": "Coco"}, "mome_x", LOG, root=tmp_path) == {"state": "untrained"}
    with pytest.raises(FileNotFoundError, match="train_victim"):
        load_victim_state(m, {"dataset": "Coco", "victim_state": "partial"}, "mome_x", LOG, root=tmp_path)
    with pytest.raises(ValueError):
        load_victim_state(m, {"dataset": "Coco", "victim_state": "half"}, "mome_x", LOG, root=tmp_path)
    trained = torch.nn.Linear(3, 2)
    d = tmp_path / "victims" / "mome_x" / "Coco"
    d.mkdir(parents=True)
    torch.save({"model": trained.state_dict()}, d / "partial.pt")
    (d / "partial.json").write_text(json.dumps({"epochs": 1, "val_loss": 2.5, "recipe": {"tau": 0.07}}))
    rec = load_victim_state(m, {"dataset": "Coco", "victim_state": "partial"}, "mome_x", LOG, root=tmp_path)
    assert torch.equal(m.weight, trained.weight) and rec["sha256"] == sha256_file(d / "partial.pt")
    assert rec["epochs"] == 1 and rec["state"] == "partial"
    torch.save({"model": {"weight": trained.weight}}, d / "converged.pt")              # missing bias: strict load
    with pytest.raises(RuntimeError):
        load_victim_state(m, {"dataset": "Coco", "victim_state": "converged"}, "mome_x", LOG, root=tmp_path)


def test_tb_g_info_nce():
    sys.path.insert(0, str(REPO / "scripts" / "train"))
    import train_victim
    z = torch.nn.functional.normalize(torch.randn(16, 32, generator=torch.Generator().manual_seed(2)), dim=1)
    good, acc = train_victim.info_nce(z, z, 0.07)
    bad, acc_bad = train_victim.info_nce(z, z[torch.randperm(16, generator=torch.Generator().manual_seed(3))], 0.07)
    assert acc == 1.0 and good < 0.1 and bad > good + 1.0 and acc_bad < 0.5


def test_tb_h_text_mean():
    sys.path.insert(0, str(REPO / "scripts" / "exp"))
    import run_one
    rows = [{"bleu": "0.5", "perfect_match": "True"}, {"bleu": "1.0", "perfect_match": "False"}]
    assert run_one._text_mean(rows, ("bleu", "perfect_match", "absent")) == {"bleu": 0.75, "perfect_match": 0.5,
                                                                              "absent": None}
