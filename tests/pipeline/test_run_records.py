"""T6 additive run records (docs/PHASE1_REFACTOR_PLAN.md §1.6, Phase-1 step 5).

T6a  start() writes legacy_config.yml (byte copy), cli_args.json and, for the Hydra entry, config.yaml/.txt
T6b  target_selection.json is rewritten after every selection (survives a kill without unwinding)
T6c  run() writes runtime_report.json in `finally`: status ok, or error + traceback, and re-raises unchanged
T6d  a record that cannot be written never masks the run's own result
"""
from __future__ import annotations

import json
from argparse import Namespace

import pytest

from src.pipeline.run_records import RunRecords


def _start(tmp_path, hydra=None):
    cfg = tmp_path / "in.yml"
    cfg.write_bytes(b"optim: joint\r\nrestarts: 2\n")             # odd line ending on purpose: copy is byte-exact
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    rec = RunRecords("joint", hydra=hydra)
    rec.start(run_dir, str(cfg), Namespace(seq_len=10, model_name="mome_small_patch16_depth6"))
    return rec, run_dir, cfg


def test_t6a_start_legacy(tmp_path):
    rec, run_dir, cfg = _start(tmp_path)
    assert (run_dir / "legacy_config.yml").read_bytes() == cfg.read_bytes()
    assert json.loads((run_dir / "cli_args.json").read_text())["seq_len"] == 10
    assert not (run_dir / "config.yaml").exists() and not (run_dir / "config.txt").exists()


def test_t6a_start_hydra(tmp_path):
    rec, run_dir, _ = _start(tmp_path, hydra={"config_yaml": "a: 1\n", "overrides": ["experiment=golden_G1"]})
    assert (run_dir / "config.yaml").read_text() == "a: 1\n"
    assert (run_dir / "config.txt").read_text().splitlines() == [
        "python scripts/run_attack.py experiment=golden_G1", "experiment=golden_G1"]


def test_t6b_targets_incremental(tmp_path):
    rec, run_dir, _ = _start(tmp_path)
    path = run_dir / "target_selection.json"
    assert json.loads(path.read_text())["selections"] == []
    rec.add_targets(0, 0, [5])
    rec.add_targets(0, 1, [10, 11])
    assert json.loads(path.read_text())["selections"] == [
        {"epoch": 0, "exp_index": 0, "target_ids": [5]}, {"epoch": 0, "exp_index": 1, "target_ids": [10, 11]}]


def test_t6c_report_ok_and_error(tmp_path):
    rec, run_dir, _ = _start(tmp_path)
    rec.note(set_seed=None, model_seed=1234)
    rec.finish(None)
    rep = json.loads((run_dir / "runtime_report.json").read_text())
    assert rep["status"] == "ok" and rep["error"] is None and rep["notes"]["model_seed"] == 1234
    assert rep["entry"] == "legacy" and "torch" in rep["environment"]

    (tmp_path / "b").mkdir()
    rec2, run_dir2, _ = _start(tmp_path / "b")
    try:
        raise UnboundLocalError("cannot access local variable 'init_txt'")
    except UnboundLocalError as exc:
        rec2.finish(exc)
    rep2 = json.loads((run_dir2 / "runtime_report.json").read_text())
    assert rep2["status"] == "error" and rep2["error"]["type"] == "UnboundLocalError"
    assert "init_txt" in rep2["error"]["traceback"]


def test_t6c_run_wrapper_writes_in_finally(tmp_path, monkeypatch):
    import src.pipeline.attack_run as ar
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    cfg = tmp_path / "in.yml"
    cfg.write_text("x: 1\n")

    def body(args, variant, records):
        records.start(run_dir, str(cfg), args)
        records.add_targets(0, 0, [7])
        raise KeyError("boom")

    monkeypatch.setattr(ar, "_run", body)
    with pytest.raises(KeyError, match="boom"):                     # the run's own exception, unchanged
        ar.run(Namespace(), variant="mm")
    rep = json.loads((run_dir / "runtime_report.json").read_text())
    assert rep["status"] == "error" and rep["variant"] == "mm" and rep["n_selections"] == 1


def test_t6d_unwritable_record_does_not_mask(tmp_path, capsys):
    rec = RunRecords("joint")
    rec.start(tmp_path / "missing_dir", str(tmp_path / "nope.yml"), Namespace())   # nothing exists: all fail
    rec.finish(None)
    err = capsys.readouterr().err
    assert "could not write legacy_config.yml" in err and "could not write runtime_report.json" in err


def test_t6d_finish_without_run_dir(capsys):
    RunRecords("joint").finish(ValueError("config missing"))
    assert "never created" in capsys.readouterr().err
