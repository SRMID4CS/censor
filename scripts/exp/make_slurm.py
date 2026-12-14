"""Write the Slurm script that works through experiments (or a machine's queue) on one machine (prep_experiments B5).

    python scripts/exp/make_slurm.py --exp S0 --machine cyberserver1 --tasks 1 --time 01:00:00
    python scripts/exp/make_slurm.py --queue cyberserver1 --machine cyberserver1      # experiments/queues/*.queue
    sbatch slurm/<name>.sbatch

The script is a short array of WORKERS, not one element per job: each task holds one GPU for --time, runs
run_local.py (jobs_per_gpu jobs side by side, finished keys skipped), starts no job that would pass the time limit, and
the next task goes on from there. A task that finds nothing left ends in seconds. This keeps the array far below the
QoS job limit (Slurm counts every array element) and never waits in the queue between two jobs.

Requests are PER TASK (one GPU); a request above the QoS caps of the profile (`qos_caps`) is refused, since it would stay
pending forever. Tasks at once = what the caps allow: 1 under low_gpu / job_array / lng_job, 2 under --qos hig_gpu.
Submitting again after a failure, a kill or a partial run is always safe.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--exp", nargs="+"); src.add_argument("--queue")
    ap.add_argument("--machine", required=True)
    ap.add_argument("--filter", action="append"); ap.add_argument("--shard")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--tasks", type=int, help="array length (default 8, at most the QoS max_jobs)")
    ap.add_argument("--jobs-per-gpu", type=int, help="default: the profile's jobs_per_gpu")
    ap.add_argument("--qos", help="override the profile's QoS (must be in its qos_caps)")
    ap.add_argument("--long", action="store_true", help="use the machine's long QoS (qos_long)")
    ap.add_argument("--cpus", type=int); ap.add_argument("--mem-gb", type=int)
    ap.add_argument("--time", help="per task, HH:MM:SS (default: the profile's time)")
    ap.add_argument("--name", help="file / job name (default: the queue or experiment names)")
    a = ap.parse_args()
    need = ("partition", "qos", "output_root", "data_root", "assets", "repo", "paths_preset")
    prof = common.machine(a.machine, need=need)
    if prof["scheduler"] != "slurm":
        sys.exit(f"{a.machine} has scheduler {prof['scheduler']}: use run_local.py")
    rows = common.select_jobs(a.exp, a.queue, a.filter, a.shard)
    root = common.runs_root(prof)
    pending = [r for r in rows if common.state(root / r["run_key"], float(prof["max_wall_hours"])) != "done"]
    if not pending:
        sys.exit(f"[make_slurm] nothing pending: all {len(rows)} jobs are DONE")
    pack = a.jobs_per_gpu or int(prof.get("jobs_per_gpu", 1))
    qos = a.qos or (prof["qos_long"] if a.long else prof["qos"])
    time_s = a.time or ("47:30:00" if a.long else str(prof.get("time", f"{int(prof['max_wall_hours'])}:00:00")))
    cpus, mem = a.cpus or int(prof.get("cpus_per_task", 4)), a.mem_gb or int(prof.get("mem_gb", 32))
    hours = int(time_s.split(":")[0]) + int(time_s.split(":")[1]) / 60
    caps, at_once, tasks = prof.get("qos_caps") or {}, int(prof.get("max_concurrent_gpus", 1)), a.tasks or 8
    if caps:
        if qos not in caps:
            sys.exit(f"[make_slurm] QoS {qos!r} is not in the {a.machine} qos_caps {sorted(caps)}")
        c = caps[qos]
        bad = [f"{n} {v} > {c[k]}" for n, v, k in (("cpus", cpus, "cpus"), ("mem_gb", mem, "mem_gb"), ("hours", hours, "hours"))
               if v > c[k]]
        if bad:
            sys.exit(f"[make_slurm] REFUSED: the request exceeds the {qos} caps ({', '.join(bad)}); it would pend forever")
        at_once = min(c["gpus"], c["cpus"] // cpus, c["mem_gb"] // mem, c["max_jobs"])
        tasks = min(tasks, c["max_jobs"])
    at_once = min(at_once, tasks)
    name = a.name or (a.machine if a.queue == a.machine else f"{a.queue or '-'.join(a.exp)}_{a.machine}")
    out = common.REPO / "slurm"; (out / "logs").mkdir(parents=True, exist_ok=True)
    work = [f"--queue {a.queue}"] if a.queue else [f"--exp {' '.join(a.exp)}"]
    work += [f"--filter {f}" for f in a.filter or []] + ([f"--shard {a.shard}"] if a.shard else [])
    work += ["--retry-failed"] if a.retry_failed else []
    job_h = min(float(prof.get("job_hours", 4)), hours / 4)          # assumed job length until one has finished
    conda = prof.get("conda", "~/miniconda3/bin/conda")
    nodeline = f"\n#SBATCH --nodelist={prof['nodelist']}" if prof.get("nodelist") else ""
    acctline = f"\n#SBATCH --account={prof['account']}" if prof.get("account") else ""
    script = f"""#!/bin/bash
#SBATCH --job-name=censor-{name}
#SBATCH --partition={prof['partition']}
#SBATCH --qos={qos}{acctline}
#SBATCH --gres={prof.get('gres', 'gpu:1')}
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}G
#SBATCH --time={time_s}
#SBATCH --array=0-{tasks - 1}%{at_once}
#SBATCH --chdir=/tmp
#SBATCH --output=/tmp/censor_{name}_%A_%a.out{nodeline}
# generated by scripts/exp/make_slurm.py: {len(pending)} jobs to do, {pack} side by side per task
# Slurm itself only touches /tmp of the node; the script enters the repo and opens the real log on its own. On
# CYBERSERVER1 (2026-12-14) jobs started this way worked, while another one ended with 0:53 (cause not confirmed).
# Exit 10 = cannot enter the repo, 13 = cannot write the log.
REPO={prof['repo']}
for i in $(seq 30); do [ -d "$REPO/scripts" ] && break; sleep 2; done      # a network home may be mounted on first use
cd "$REPO" || exit 10
LOG=slurm/logs/{name}_${{SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}}_$SLURM_ARRAY_TASK_ID.out
mkdir -p slurm/logs && touch "$LOG" || exit 13
exec >> "$LOG" 2>&1
set -eo pipefail
eval "$({conda} shell.bash hook)"
conda activate {prof['env_name']}
export CENSOR_DATA_ROOT={prof['data_root']} CENSOR_OUTPUT_ROOT={prof['output_root']} CENSOR_ASSETS={prof['assets']}
source scripts/setup/env.sh
echo "[slurm] job $SLURM_JOB_ID task $SLURM_ARRAY_TASK_ID on $(hostname), commit $(git rev-parse --short HEAD), $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total --format=csv -l 60 > "${{LOG%.out}}.gpu.csv" &
trap "kill $! 2>/dev/null || true" EXIT
python -u scripts/exp/run_local.py --machine {a.machine} {' '.join(work)} --parallel {pack} --time-limit {hours - 0.25:.2f} --job-hours {job_h:.2f}
echo "[slurm] task end $(date)"
"""
    (out / f"{name}.sbatch").write_text(script)
    print(f"[make_slurm] {len(pending)} jobs to do ({len(rows) - len(pending)} of {len(rows)} done); {tasks} tasks, {at_once} at "
          f"once; per task: 1 GPU, {pack} jobs side by side, {cpus} CPU, {mem}G, {time_s}, QoS {qos}")
    print(f"[make_slurm] next:  sbatch slurm/{name}.sbatch   (logs: slurm/logs/{name}_<jobid>_<task>.out, GPU use: .gpu.csv)")


if __name__ == "__main__":
    main()
