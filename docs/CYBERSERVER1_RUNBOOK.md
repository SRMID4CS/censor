# CYBERSERVER1 runbook: set up → test → run → watch → bring results home

> **ON HOLD since 2026-12-15:** jobs on the cluster kept failing. What is known and where to resume: `ROADMAP.md`,
> Backlog, "CYBERSERVER1 on hold". Its work list moved to `experiments/queues/aws_g6_2x.queue`, so §3 needs a new
> `cyberserver1.queue` first.

Limits and rules of the cluster: `docs/RMIT_GPU_ACCESS.md`. Profile: `configs/machines.yaml: cyberserver1`. Work list:
`experiments/queues/cyberserver1.queue`. AWS: `docs/AWS_G6_RUNBOOK.md`.

| Where | What you do there |
|---|---|
| **School laptop**, PowerShell, VPN on | `ssh` into the cluster, `scp` the results out |
| **Cluster login node** (bash, over ssh) | everything else on this page. It has no GPU: GPU work goes through Slurm |
| **Personal laptop** (WSL) | imports the results; also the only place that plans, commits and pushes |

`<you>` = your RMIT ID. Never edit tracked files or run `plan.py` on the cluster: a run refuses a modified checkout.

## 1. Set up (once, 30–60 min, mostly downloads)

```powershell
ssh <you>@cyberserver1head.csit.local
```

```bash
git clone -b vm-alpha-FedCola https://github.com/SRMID4CS/censor.git ~/censor && cd ~/censor
bash scripts/setup/cluster_checks.sh 2>&1 | tee ~/cluster_checks.txt          # ~1 min + the wait for a GPU
```

Look at two things in the output:

- **"internet from the login node"**: the four lines must show a number, not `000` or `FAIL`. No internet: go to §7.
- **"QoS limits"**: the caps should match `docs/RMIT_GPU_ACCESS.md` §4. If they differ, stop and tell me.

Then one command does the rest (conda, environment, weights, data, checks). Run it inside `tmux`, so a dropped VPN does
not stop it. After any failure, run the same command again: finished steps are skipped.

```bash
tmux new -s setup                                    # no tmux on the node? run the next line without it
bash scripts/setup/bootstrap.sh cyberserver1 2>&1 | tee -a ~/bootstrap.log
```

It must end with `[selftest] ALL PASS` (that part runs on a GPU node) and `[bootstrap] done`. Then `source ~/.bashrc`.

## 2. Test (S0: 15 tiny jobs, ≈ 15 min plus the wait for a GPU)

```bash
cd ~/censor
python scripts/exp/make_slurm.py --exp S0 --machine cyberserver1 --tasks 1 --time 01:30:00
sbatch slurm/S0_cyberserver1.sbatch
python scripts/exp/status.py --exp S0 --machine cyberserver1 --detail          # repeat until: done 15, failed 0
```

Then bring the S0 results home (§5) with `~/cluster_checks.txt`, as a test of that path too.

**How many jobs per GPU?** The profile starts at 2. Measure once whether more pays on this machine (≈ 15 min). On the
laptop, 2 side by side give only 4 % more than 1, but the A40 node may differ:

```bash
bash scripts/setup/gpu_run.sh --time 01:00:00 --cpus 8 --mem 32 -- bash scripts/bench/pack_curve.sh 1 2 3 4
```

Use the count N where `MACHINE … steps/s` stops growing (by less than ≈ 5 %), as `--jobs-per-gpu N` in §3. With equal
speed take the smaller N: jobs then end sooner, and less is lost when a task reaches its time limit.

## 3. Run

```bash
cd ~/censor && git pull
python scripts/exp/make_slurm.py --queue cyberserver1 --machine cyberserver1   # add --jobs-per-gpu N from §2
sbatch slurm/cyberserver1.sbatch
```

That is all: 120 jobs, in the order of the queue file (X02 on COCO, then the X13 baselines on COCO). If the A40 is as
fast as the laptop, this takes about 4–5 days of GPU time; `status.py` shows the real figure once a few jobs are done.

How it uses the limits:

- One submission = 8 array tasks of 23.5 h, one at a time (`low_gpu` gives you 1 GPU). Each task keeps the GPU full with
  jobs, starts none that would not finish in time, and the next task goes on where it stopped.
- Finished jobs are never repeated. If a task is killed, its unfinished jobs start again in the next task.
- If the array ends before the work does, run the same two commands again.

**Two GPUs at once** (`hig_gpu`: 2 GPUs, 16 CPU, 64 GB, 2 jobs, lower priority) halves the time. Your access notes keep
this QoS for jobs that need 2 GPUs, so ask the cluster admins first. Then submit this instead of the command above (its
array has only 2 tasks, so submit again each day):

```bash
python scripts/exp/make_slurm.py --queue cyberserver1 --machine cyberserver1 --qos hig_gpu && sbatch slurm/cyberserver1.sbatch
```

## 4. Watch

| Command | Shows |
|---|---|
| `python scripts/exp/status.py --queue cyberserver1 --machine cyberserver1 --detail` | done / running / failed per step, time left; each running or failed job with its log file and last line |
| `squeue -u $USER` | Slurm's view: `R` running, `PD` waiting and why |
| `tail -f slurm/logs/cyberserver1_<jobid>_<task>.out` | the worker: one line per finished job |
| `tail -f ~/censor_runs/runs/<key>/run.log` | one job's own log |
| `ls ~/censor_runs/runs/<key>/export/` | one job's result files (`result.json`, images, trace) |
| `tail slurm/logs/cyberserver1_<jobid>_<task>.gpu.csv` | GPU use and memory of a running task, one line a minute |
| `bash scripts/setup/gpu_run.sh nvidia-smi` | a GPU node's `nvidia-smi`; only when none of your jobs runs (1 GPU per user) |
| `sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS` | finished tasks: state, time, memory |

| To | Do |
|---|---|
| stop after the jobs now running | `touch ~/censor_runs/STOP`. Remove the file before you submit again |
| stop now | `scancel <jobid>` |
| run failed jobs again | read their `run.log` first, then `make_slurm.py` with `--retry-failed`, and `sbatch` |

`PD` reasons: `Priority` / `Resources` = waiting for a free GPU (normal); `QOSMax…` while another task of yours is
running = normal, the next task waits its turn. `QOSMaxMemoryPerUser` on a job you typed yourself = `--mem` is missing.

Use `gpu_run.sh`, not `srun`: here `srun` got a GPU but printed nothing. A task that ends at once without a log in
`slurm/logs/`: `sacct -j <jobid> --format=JobID,State,ExitCode,NodeList%30` (10 = cannot enter the repo, 13 = cannot
write the log, 0:53 = Slurm could not open the job's working folder or output file).

## 5. Bring the results home (any time, also while jobs run)

```bash
python scripts/exp/export_results.py --machine cyberserver1                    # prints the archive name
```

School laptop, PowerShell:

```powershell
scp <you>@cyberserver1head.csit.local:censor_export/<archive> $HOME\Downloads\
```

Move the archive to the personal laptop (USB / OneDrive), then in WSL, in `/mnt/d/repos/censor` with the `censor` env:

```bash
python scripts/exp/import_results.py /mnt/c/Users/<user>/Downloads/<archive>
python scripts/exp/status.py --queue cyberserver1
python scripts/exp/aggregate.py --exp X02
```

An archive holds only small files (≈ 0.2 MB per job). Importing the same one, or an older one, changes nothing.

## 6. New work or new code

Personal laptop: plan, edit the queue file, commit, push. Cluster: `git pull`, then §3 again. **Pull only when nothing is
running** (`squeue -u $USER` is empty), unless the change is only docs, manifests or queue files.

Disk: quota 100 GB; setup ≈ 12 GB, then ≈ 3 MB per job. Check: `du -sh ~/censor_runs`.

## 7. No internet on the login node

Stop, and bring `~/cluster_checks.txt` home: the Python environment then has to be built elsewhere and carried over.
Weights and data already have a path: `scripts/setup/pack_bundle.sh` (personal laptop) → `scp` →
`scripts/setup/unpack_bundle.sh` (cluster).
