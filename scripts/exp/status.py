"""Progress of experiments or of a machine's queue: done / running / failed / pending, job-hours used, what is left
(prep_experiments B6).

    python scripts/exp/status.py --exp S0 --machine laptop              # + the local runs of that machine
    python scripts/exp/status.py --queue cyberserver1 --machine cyberserver1 --detail
    python scripts/exp/status.py --exp X13                              # synced results only (results/runs/*)
    python scripts/exp/status.py --all

State per key = the best over every place it is visible (done > running > failed > stale > pending; stale = its runner
died, the next worker takes it again). job-h = summed wall time of jobs (N jobs side by side use N job-h per hour);
left = pending jobs x the mean wall of finished jobs with the same `attack` level (overall mean when none finished yet).
--detail lists the running and failed jobs with their log file and its last line.
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

RANK = {"done": 4, "running": 3, "failed": 2, "stale": 1, "pending": 0}


def key_state(key: str, places: list[tuple[Path, float]]) -> tuple[str, float | None, Path | None]:
    best, wall, where = "pending", None, None
    for root, wall_h in places:
        d = root / key
        if not d.exists():
            continue
        s = common.state(d, wall_h)
        if RANK[s] > RANK[best]:
            best, where = s, d
        if s == "done" and wall is None:
            wall = common.done_wall(d) or None
    return best, wall, where


def last_line(p: Path) -> str:
    """Last non-empty piece of a log (progress bars rewrite one line with \\r)."""
    if not p.exists():
        return ""
    with p.open("rb") as f:
        f.seek(max(0, p.stat().st_size - 4096))
        parts = [x.strip() for x in f.read().decode("utf-8", "replace").replace("\r", "\n").split("\n") if x.strip()]
    return parts[-1][:160] if parts else ""


def detail(r: dict, s: str, d: Path) -> str:
    try:
        m = json.loads((d / s.upper()).read_text())
    except (OSError, ValueError):
        m = {}
    age = f"{(time.time() - m['started_epoch']) / 3600:.1f} h" if m.get("started_epoch") else "?"
    info = f"for {age} on {m.get('host', '?')} gpu {m.get('gpu')}" if s == "running" else f"{age} ago: {m.get('error', '?')}"
    return (f"    {s:7s} {r['run_key']} {r['xid']} {json.dumps(r['cell'])} target {r['target_id']} {info}\n"
            f"            {d / 'run.log'}: {last_line(d / 'run.log')}")


def report(name: str, rows: list[dict], places: list[tuple[Path, float]], show: bool = False) -> None:
    counts, walls, left_by, lines = collections.Counter(), collections.defaultdict(list), collections.Counter(), []
    for r in rows:
        s, w, d = key_state(r["run_key"], places)
        counts[s] += 1
        lvl = r["cell"].get("attack", "-")
        if s == "done":
            if w:
                walls[lvl].append(w)
        else:
            left_by[lvl] += 1
        if show and s in ("running", "failed") and d:
            lines.append(detail(r, s, d))
    allw = [w for ws in walls.values() for w in ws]
    left = sum(n * (statistics.mean(walls[l]) if walls[l] else (statistics.mean(allw) if allw else float("nan")))
               for l, n in left_by.items()) / 3600
    eta = f", ≈ {left / counts['running']:.1f} h at {counts['running']} at a time" if counts["running"] and allw else ""
    print(f"{name:6s} jobs {len(rows):5d} | done {counts['done']:4d} running {counts['running']:3d} failed "
          f"{counts['failed']:3d} stale {counts['stale']:3d} pending {counts['pending']:4d} | job-h used {sum(allw) / 3600:7.2f} "
          f"left ~{left:7.2f} (from {len(allw)} finished){eta}")
    for x in lines:
        print(x)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--exp", nargs="+"); src.add_argument("--queue"); src.add_argument("--all", action="store_true")
    ap.add_argument("--machine"); ap.add_argument("--filter", action="append"); ap.add_argument("--detail", action="store_true")
    a = ap.parse_args()
    places = [(p, 1e9) for p in sorted((common.RESULTS / "runs").glob("*")) if p.is_dir()]
    if a.machine:
        prof = common.machine(a.machine)
        if prof.get("output_root") not in (None, "OWNER"):
            places.insert(0, (common.runs_root(prof), float(prof["max_wall_hours"])))
    if a.queue:
        for xid, fl in common.read_queue(a.queue):
            print(f"-- {xid} {' '.join(fl)}")
            report(xid, common.select(common.read_manifest(xid), fl + (a.filter or []), None), places, a.detail)
        report("TOTAL", common.select_jobs(None, a.queue, a.filter), places)
        return
    for x in [p.stem for p in sorted(common.MANIFESTS.glob("*.csv"))] if a.all else a.exp:
        report(x, common.select(common.read_manifest(x), a.filter, None), places, a.detail)


if __name__ == "__main__":
    main()
