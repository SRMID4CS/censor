"""Per-experiment progress: done / running / failed / pending, GPU-hours used and an estimate of what is left
(prep_experiments B6).

    python scripts/exp/status.py --exp S0 --machine laptop      # + the local runs of that machine
    python scripts/exp/status.py --exp X13                      # synced results only (results/runs/*)
    python scripts/exp/status.py --all

State per key = the best over every place it is visible (done > running > failed > stale > pending). GPU-h left =
pending jobs x the mean wall of finished jobs with the same `attack` level (overall mean when none finished yet).
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

RANK = {"done": 4, "running": 3, "failed": 2, "stale": 1, "pending": 0}


def key_state(key: str, places: list[tuple[Path, float]]) -> tuple[str, float | None]:
    best, wall = "pending", None
    for root, wall_h in places:
        d = root / key
        if not d.exists():
            continue
        s = common.state(d, wall_h)
        if RANK[s] > RANK[best]:
            best = s
        if s == "done" and wall is None:
            try:
                wall = json.loads((d / "DONE").read_text()).get("wall_seconds")
            except Exception:  # noqa: BLE001
                pass
    return best, wall


def report(xid: str, places: list[tuple[Path, float]]) -> None:
    rows = common.select(common.read_manifest(xid), None, None)
    counts, walls, pending_by = collections.Counter(), collections.defaultdict(list), collections.Counter()
    for r in rows:
        s, w = key_state(r["run_key"], places)
        counts[s] += 1
        lvl = r["cell"].get("attack", "-")
        if s == "done" and w:
            walls[lvl].append(w)
        elif s in ("pending", "stale", "failed", "running"):
            pending_by[lvl] += 1
    allw = [w for ws in walls.values() for w in ws]
    used = sum(allw) / 3600
    left = sum(n * (statistics.mean(walls[l]) if walls[l] else (statistics.mean(allw) if allw else float("nan")))
               for l, n in pending_by.items()) / 3600
    print(f"{xid:6s} jobs {len(rows):5d} | done {counts['done']:4d} running {counts['running']:3d} failed "
          f"{counts['failed']:3d} stale {counts['stale']:3d} pending {counts['pending']:4d} | GPU-h used {used:7.2f} "
          f"left ~{left:7.2f} (from {len(allw)} finished)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp"); ap.add_argument("--all", action="store_true"); ap.add_argument("--machine")
    a = ap.parse_args()
    places = [(p, 1e9) for p in sorted((common.RESULTS / "runs").glob("*")) if p.is_dir()]
    if a.machine:
        prof = common.machine(a.machine)
        if prof.get("output_root") not in (None, "OWNER"):
            places.insert(0, (common.runs_root(prof), float(prof["max_wall_hours"])))
    xids = [p.stem for p in sorted(common.MANIFESTS.glob("*.csv"))] if a.all else [a.exp]
    for x in xids:
        report(x, places)


if __name__ == "__main__":
    main()
