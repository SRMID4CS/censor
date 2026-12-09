"""B14: `inversefed.utils.save_to_table` without `DataFrame.append` (removed in pandas 2.0) and without the catch-all.

T-B14a  byte-identical CSVs to the pre-fix code (pandas 1.x `DataFrame.append`) over the row shapes the run loop writes:
        all-numeric (the target_id 10 -> 10.0 quirk), list / string / bool / None values, new columns in a later row
T-B14b  works with `DataFrame.append` absent (pandas >= 2.0, where the pre-fix code raised at the first table)
T-B14c  an existing table that cannot be read is moved aside to `.corrupt-<time>` (it used to be silently replaced)
T-B14d  dryrun writes nothing
"""
from __future__ import annotations

import os

import pandas as pd
import pytest

from inversefed.utils import save_to_table

ROWS = [  # (table, row) in write order; a table's second row may add columns
    ("num", dict(target_id=10, psnr=9.5, ssim=0.1)),
    ("num", dict(target_id=20, psnr=8.25, ssim=0.2)),
    ("txt", dict(target_id=10, bleu=0.34, precisions=[0.72, 0.625], rouge1=0.61)),
    ("txt", dict(target_id=20, bleu=1.0, precisions=[1.0, 1.0], rouge1=1.0, length_infered=True, perf_iter=-1)),
    ("cfg", dict(exp_name="a", restarts=4, project=True, dcba=None, steps=[1000, 2000], lr=0.03)),
    ("cfg", dict(exp_name="b", restarts=1, project=False, dcba=None, steps=[13], lr=0.1, extra="x")),
    ("best", dict(target_id=10, Best_layer_num=3, layer0_psnr=8.9, layer1_psnr=-1)),
]


def _legacy_save_to_table(out_dir, name, dryrun, **kwargs):
    """The pre-B14 function, verbatim (needs pandas < 2.0)."""
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    fname = os.path.join(out_dir, f'table_{name}.csv')
    fieldnames = list(kwargs.keys())
    try:
        if os.path.isfile(fname):
            old_table = pd.read_csv(fname)
        data = old_table.append(kwargs, ignore_index=True)
    except Exception:
        data = pd.DataFrame(columns=fieldnames)
        data = data.append(kwargs, ignore_index=True)
    if not dryrun:
        data.to_csv(fname, index=None)


def _write_all(fn, out_dir):
    for name, row in ROWS:
        fn(str(out_dir), name, False, **row)
    return {n: open(os.path.join(out_dir, f"table_{n}.csv"), "rb").read() for n in {r[0] for r in ROWS}}


@pytest.mark.skipif(not hasattr(pd.DataFrame, "append"), reason="the pre-fix reference needs pandas < 2.0")
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_b14a_byte_identical_to_the_pre_fix_tables(tmp_path):
    new = _write_all(save_to_table, tmp_path / "new")
    old = _write_all(_legacy_save_to_table, tmp_path / "old")
    assert new == old
    assert new["num"].splitlines()[1].startswith(b"10.0,")        # the quirk is kept (golden tables unchanged)
    assert new["txt"].splitlines()[1].startswith(b"10,")


def test_b14b_no_dataframe_append_needed(tmp_path, monkeypatch):
    monkeypatch.delattr(pd.DataFrame, "append", raising=False)
    tables = _write_all(save_to_table, tmp_path)
    assert len(tables["num"].splitlines()) == 3 and len(tables["cfg"].splitlines()) == 3


def test_b14c_unreadable_table_is_moved_aside(tmp_path, capsys):
    fname = tmp_path / "table_e.csv"
    fname.write_text("")                                           # e.g. a run killed while writing
    save_to_table(str(tmp_path), "e", False, target_id=30, psnr=7.0)
    aside = [p for p in os.listdir(tmp_path) if p.startswith("table_e.csv.corrupt-")]
    assert len(aside) == 1
    assert "[B14]" in capsys.readouterr().out
    assert pd.read_csv(fname).shape == (1, 2)


def test_b14d_dryrun_writes_nothing(tmp_path):
    save_to_table(str(tmp_path / "d"), "x", True, a=1)
    assert not os.path.exists(tmp_path / "d" / "table_x.csv")
