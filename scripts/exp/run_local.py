"""The worker: run the pending jobs of experiments (or of a machine's queue) on THIS machine, N at a time over its GPUs.
Used as it is on the laptop and on AWS, and inside every Slurm task (make_slurm.py).

    python scripts/exp/run_local.py --exp S0 --machine laptop --parallel 2
    python scripts/exp/run_local.py --queue alpha --machine alpha                      # experiments/queues/*.queue
    python scripts/exp/run_local.py --exp X13 --machine laptop --filter attack=ig,ig_mmgia --limit 10 --dry

Jobs start in queue order, each on the next free slot; slots = --parallel (default gpus x jobs_per_gpu of the profile),
spread evenly over the GPUs (CUDA_VISIBLE_DEVICES if set, e.g. by Slurm, else GPU 0..gpus-1 of the profile).
Survives restarts: finished keys are skipped, and the job of a worker that died is picked up again. Several workers may
share one output root (keys are claimed atomically).

--filter axis=level[,level] | target_id=N | seed=N (repeatable, all must match); --shard i/N splits the list.
--time-limit H: start a job only if it should end within H hours of the worker's start (longest finished job of the list
x 1.15; --job-hours / the profile's job_hours until one has finished).
To drain a worker (let running jobs finish, start no new one):  touch <output_root>/STOP   (remove it to go on).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def gpu_slots(prof: dict, parallel: int | None) -> list[str]:
    """One GPU id per slot, round robin: 4 GPUs, 8 slots -> 0 1 2 3 0 1 2 3."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpus = [g.strip() for g in vis.split(",") if g.strip()] if vis else [str(i) for i in range(int(prof.get("gpus", 1)))]
    n = parallel or int(prof.get("jobs_per_gpu", 1)) * len(gpus)
    return [gpus[i % len(gpus)] for i in range(n)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--exp", nargs="+"); src.add_argument("--queue")
    ap.add_argument("--machine", required=True)
    ap.add_argument("--parallel", type=int, help="jobs at a time, over all GPUs")
    ap.add_argument("--filter", action="append"); ap.add_argument("--shard"); ap.add_argument("--limit", type=int)
    ap.add_argument("--time-limit", type=float, metavar="H"); ap.add_argument("--job-hours", type=float)
    ap.add_argument("--dry", action="store_true", help="list the pending jobs and stop")
    ap.add_argument("--allow-dirty", action="store_true"); ap.add_argument("--retry-failed", action="store_true")
    a = ap.parse_args()
    prof = common.machine(a.machine, need=("output_root", "data_root", "assets", "paths_preset"))
    slots = gpu_slots(prof, a.parallel)
    rows = common.select_jobs(a.exp, a.queue, a.filter, a.shard)
    root, wall_h = common.runs_root(prof), float(prof["max_wall_hours"])
    runnable = ("pending", "stale", "failed") if a.retry_failed else ("pending", "stale")
    todo = [r for r in rows if common.state(root / r["run_key"], wall_h) in runnable][:a.limit]
    what = f"queue {a.queue}" if a.queue else " ".join(a.exp)
    print(f"[run_local] {what} on {a.machine}: {len(rows)} selected, {len(todo)} to run, {len(slots)} at a time "
          f"on GPU {','.join(dict.fromkeys(slots))}", flush=True)
    if a.dry:
        for r in todo:
            print(f"  {r['run_key']} {r['xid']:5s} {json.dumps(r['cell'])} target {r['target_id']}")
        return
    if common.git_state()["dirty"] and not a.allow_dirty:
        sys.exit("[run_local] refusing: tracked files modified; commit, or pass --allow-dirty")

    t0, lock, it = time.time(), threading.Lock(), iter(todo)
    seen = {"longest": max((common.done_wall(root / r["run_key"]) for r in rows), default=0.0), "ok": 0, "run": 0, "stop": None}

    def may_start() -> bool:
        if seen["stop"]:
            return False
        if (root.parent / "STOP").exists():
            seen["stop"] = f"{root.parent / 'STOP'} exists"
        elif a.time_limit:
            need = (seen["longest"] / 3600 * 1.15) or a.job_hours or float(prof.get("job_hours", 4))
            if (time.time() - t0) / 3600 + need > a.time_limit:
                seen["stop"] = f"a job may need {need:.1f} h, past the {a.time_limit:g} h limit"
        return seen["stop"] is None

    def worker(gpu: str) -> None:
        while True:
            with lock:
                r = next(it, None) if may_start() else None
            if r is None:
                return
            if common.state(root / r["run_key"], wall_h) not in runnable:     # another worker was faster
                continue
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
            if prof.get("omp_threads"):
                env.setdefault("OMP_NUM_THREADS", str(prof["omp_threads"]))
            cmd = [sys.executable, str(Path(__file__).parent / "run_one.py"), "--machine", a.machine, "--key", r["run_key"]]
            cmd += ["--allow-dirty"] * a.allow_dirty + ["--retry-failed"] * a.retry_failed
            t = time.time()
            rc = subprocess.run(cmd, cwd=common.REPO, env=env).returncode
            with lock:
                seen["run"] += 1; seen["ok"] += rc == 0
                seen["longest"] = max(seen["longest"], time.time() - t)

    threads = [threading.Thread(target=worker, args=(g,)) for g in slots]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    except KeyboardInterrupt:                                # Ctrl-C also reached the jobs: start no new one
        seen["stop"] = "Ctrl-C"
        for t in threads:
            if t.is_alive():
                t.join()
    left = sum(common.state(root / r["run_key"], wall_h) in runnable for r in rows)
    print(f"[run_local] finished: {seen['ok']}/{seen['run']} runner exits ok, {left} still to run"
          + (f"; stopped early: {seen['stop']}" if seen["stop"] else "")
          + f" (per-job outcome: python scripts/exp/status.py {'--queue ' + a.queue if a.queue else '--exp ' + a.exp[0]}"
            f" --machine {a.machine})")


if __name__ == "__main__":
    main()
