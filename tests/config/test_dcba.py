"""T1: the DCBA generator reproduces every committed `steps:` list (explicit + commented) with L1 diff 0.

Phase-0 measured this with probe_dcba.py; this pins it so Phase-1 can express `steps` as (total, peak, sigma).
"""
from __future__ import annotations

import glob
import re

from tests.conftest import PROJECT_ROOT
from src.config.dcba import gaussian_steps, uniform_steps

_STEPS = re.compile(r"^\s*#?\s*steps\s*:\s*\[([\d,\s]+)\]\s*#?\s*(.*)$")
_LAYER = re.compile(r"layer\s*(\d+)")
_SIGMA = re.compile(r"[Ss]igma\s*=\s*(\d+)")
_TOTAL = re.compile(r"[Tt]otal\s*(\d+)")


def _committed_step_lists():
    """Yield (file, label, steps) for every uncommented/commented steps list in configs_*.yml."""
    seen = set()
    for f in sorted(glob.glob(str(PROJECT_ROOT / "configs_*.yml"))):
        sigma = None
        for line in open(f, encoding="utf-8"):
            m_sig = _SIGMA.search(line)
            if m_sig:
                sigma = int(m_sig.group(1))
            m = _STEPS.match(line)
            if not m:
                continue
            steps = tuple(int(v) for v in m.group(1).split(","))
            if steps in seen:
                continue
            seen.add(steps)
            yield f, m.group(2).strip(), list(steps), sigma


def _nominal_total(label: str, steps: list[int]) -> int:
    """The budget the list was generated from: the `Total N` in the comment, else the rounded sum."""
    m = _TOTAL.search(label)
    return int(m.group(1)) if m else sum(steps)


def test_t1_uniform_lists_regenerate():
    n = 0
    for f, label, steps, _ in _committed_step_lists():
        if len(set(steps)) == 1:
            total = _nominal_total(label, steps)
            assert uniform_steps(total, len(steps)) == steps, (f, label, total)
            n += 1
    assert n >= 1


def test_t1_gaussian_lists_regenerate():
    n = 0
    for f, label, steps, header_sigma in _committed_step_lists():
        if len(set(steps)) == 1:
            continue
        total = _nominal_total(label, steps)
        # Find the (peak, sigma) that regenerates it exactly from the nominal total; the comment's layer/sigma
        # are the expected answer.
        best = None
        for sigma in (3, 5, 7, 9, 11):
            for pk in range(1, len(steps) + 1):
                gen = gaussian_steps(total, pk, sigma, len(steps))
                diff = sum(abs(a - b) for a, b in zip(gen, steps))
                if best is None or diff < best[0]:
                    best = (diff, pk, sigma)
        assert best[0] == 0, f"{f} '{label}': no exact (peak,sigma) fit from total={total}, best L1={best[0]} at {best[1:]}"
        n += 1
    assert n >= 10, f"expected >=10 distinct gaussian lists, found {n}"
