"""prep_experiments Phase D tooling: named target sets, budget presets, the MSGI selection hook, every experiment def
composes, the X01 convergence analysis and the MSGI transfer statistics.

TD1  targets: eval / proxy / {use, n}; asking for more ids than the set has raises
TD2  budget: full appends the attack's overrides minus keys the cell sets; calibrated before X01 raises
TD3  msgi: selected -> +msgi=selected_<model>; refused before X05 / X06; the selection file sets both subsets and a
     cell's own subset override still wins; a cell that sets both subsets gets no hook
TD4  every experiment def: each cell composes and validates (budget full, paper subsets; one target per cell)
TD5  convergence: t_conv, GAN budget rounding, restart rule
TD6  spearman
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "exp"))
import common  # noqa: E402
import convergence  # noqa: E402
import msgi  # noqa: E402


def test_td1_target_sets():
    assert common.target_ids("eval") == list(range(10, 201, 10))
    assert common.target_ids({"use": "eval", "n": 10})[-1] == 100
    assert common.target_ids("proxy") == [1003, 1023, 1043, 1063, 1083]
    assert not set(common.target_ids("proxy")) & {t + k for t in range(10, 1001, 10) for k in (0, 5)}
    with pytest.raises(ValueError):
        common.target_ids({"use": "proxy", "n": 6})


def test_td2_budget():
    ov = common.budget_overrides("full", ["attack=ig"])
    assert ov == ["attack.budget.img_max_iterations=13000", "attack.budget.txt_max_iterations=13000",
                  "attack.flat.restarts=4"]
    assert common.budget_overrides("full", ["attack=cxgia", "attack.flat.restarts=1"]) == ["attack.flat.dcba.total=13000"]
    if not (common.BUDGETS / "calibrated.yaml").exists():
        with pytest.raises(FileNotFoundError, match="after X01"):
            common.budget_overrides("calibrated", ["attack=gifd"])
    with pytest.raises(KeyError):
        common.budget_overrides("full", ["attack=msgi"])


def test_td3_msgi_hook():
    assert common.msgi_overrides("paper", ["model=fedcola_d6"]) == []
    both = ["model=fedcola_d6", "attack.flat.img_indices=def", "attack.flat.txt_indices=def"]
    assert common.msgi_overrides("selected", both) == []
    f = common.MSGI_DIR / "selected_fedcola_d6.yaml"
    if f.exists():
        pytest.skip("a real selection exists; not overwriting it")
    with pytest.raises(FileNotFoundError, match="msgi.py select"):
        common.msgi_overrides("selected", ["model=fedcola_d6"])
    try:
        f.write_text("# @package attack.flat\nimg_indices: fedcola_img_emb\ntxt_indices: fedcola_txt_emb\n")
        base = ["model=fedcola_d6", "targets=coco_mm", "attack=cxgia"]
        hook = common.msgi_overrides("selected", base)
        assert hook == ["+msgi=selected_fedcola_d6"]
        flat = common.resolve(base + hook)[0]
        assert (flat["img_indices"], flat["txt_indices"]) == ("fedcola_img_emb", "fedcola_txt_emb")
        own = base + ["attack.flat.img_indices=def"]
        flat = common.resolve(own + common.msgi_overrides("selected", own))[0]
        assert (flat["img_indices"], flat["txt_indices"]) == ("def", "fedcola_txt_emb")   # the cell's own value wins
    finally:
        f.unlink()


@pytest.mark.parametrize("xid", sorted(p.stem for p in common.DEFS.glob("*.yaml")))
def test_td4_every_def_composes(xid, monkeypatch):
    d = common.load_def(xid)
    if d.get("budget") == "calibrated":
        d["budget"] = "full"
    monkeypatch.setattr(common, "msgi_overrides", lambda mode, ov: [])
    ov = [o for lv in d.get("axes", {}).values() for o_list in lv.values() for o in (o_list or [])]
    batch = max([int(o.split("=", 1)[1]) for o in ov if o.startswith("attack.flat.num_images=")] or [1])
    d["targets"] = {"ids": common.target_ids(d["targets"])[:batch]}   # one job per cell (one whole batch, F10)
    jobs = common.expand(d)
    assert jobs
    for j in jobs:
        flat, argv, variant = common.resolve(j["overrides"])
        steps = flat.get("steps") or []
        assert not (flat.get("img_recon_method") == "GAN_based" and len(set(steps)) > 1)   # D2: uniform only


def test_td5_convergence():
    s = [(0, 0.9), (250, 0.7), (500, 0.605), (750, 0.6), (1000, 0.601)]
    assert convergence.t_conv(s, 0.01) == 500
    assert convergence.round_budget(5001, "cxgia") == 5200 and convergence.round_budget(5001, "ig") == 6000
    prop = convergence.propose([{"attack": "gifd", "t_conv": [3000, 4000], "gain": 0.004},
                                {"attack": "gifd", "t_conv": [2000], "gain": 0.002},
                                {"attack": "ig", "t_conv": [9000], "gain": 0.05}], 0.01)
    assert prop["gifd"] == {"steps": 5200, "restarts": 1, "max_gain": 0.004}
    assert prop["ig"]["restarts"] == 4 and prop["ig"]["steps"] == 9000
    y = convergence.budget_yaml(prop)
    assert "attack.flat.dcba.total=5200" in y and "attack.budget.img_max_iterations=9000" in y


def test_td6_spearman():
    assert msgi.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1)
    assert msgi.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1)
