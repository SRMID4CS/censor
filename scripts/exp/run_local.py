"""Run the pending jobs of an experiment on THIS machine, N at a time (prep_experiments B5). Survives restarts: finished
keys are skipped, a crashed job's RUNNING marker turns stale after the machine's wall limit (or use --force).

    python scripts/exp/run_local.py --exp S0 --machine laptop --parallel 2
    python scripts/exp/run_local.py --exp X13 --machine rmit_ai_host --filter dataset=coco --limit 10 --shard 0/2

--filter axis=level | target_id=N | seed=N (repeatable, all must match); --shard i/N splits the pending list so
several machines can share one experiment without a shared lock.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True); ap.add_argument("--machine", required=True)
    ap.add_argument("--parallel", type=int); ap.add_argument("--filter", action="append")
    ap.add_argument("--limit", type=int); ap.add_argument("--shard")
    ap.add_argument("--allow-dirty", action="store_true"); ap.add_argument("--retry-failed", action="store_true")
    a = ap.parse_args()
    prof = common.machine(a.machine, need=("output_root", "data_root", "assets", "paths_preset"))
    par = a.parallel or int(prof.get("jobs_per_gpu", 1)) * int(prof.get("gpus", 1))
    rows = common.select(common.read_manifest(a.exp), a.filter, a.shard)
    root = common.runs_root(prof)
    todo = [r for r in rows if common.state(root / r["run_key"], float(prof["max_wall_hours"]))
            in (("pending", "stale", "failed") if a.retry_failed else ("pending", "stale"))]
    if a.limit:
        todo = todo[:a.limit]
    print(f"[run_local] {a.exp} on {a.machine}: {len(rows)} selected, {len(todo)} to run, {par} at a time")
    if common.git_state()["dirty"] and not a.allow_dirty:
        sys.exit("[run_local] refusing: tracked files modified; commit, or pass --allow-dirty")

    def one(r):
        cmd = [sys.executable, str(Path(__file__).parent / "run_one.py"), "--machine", a.machine, "--key", r["run_key"]]
        cmd += ["--allow-dirty"] if a.allow_dirty else []
        cmd += ["--retry-failed"] if a.retry_failed else []
        return subprocess.run(cmd, cwd=common.REPO).returncode

    with ThreadPoolExecutor(max_workers=par) as ex:
        rcs = list(ex.map(one, todo))
    print(f"[run_local] finished: {sum(rc == 0 for rc in rcs)}/{len(rcs)} runner exits ok "
          f"(per-job outcome: python scripts/exp/status.py --exp {a.exp} --machine {a.machine})")


if __name__ == "__main__":
    main()
