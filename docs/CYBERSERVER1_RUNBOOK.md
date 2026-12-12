# CYBERSERVER1 runbook (setup → test → run → watch → results home)

Facts: `docs/RMIT_GPU_ACCESS.md`. Profile: `configs/machines.yaml: cyberserver1`. Background: `docs/reviews/prep_phaseB_REPORT.md` §3.

Three machines:

| Machine | Role | Where you type |
|---|---|---|
| Personal laptop | plans manifests, commits and pushes, imports results, aggregates | WSL bash (`censor` env) |
| School laptop | VPN; only `ssh` and `scp`, one-liners | PowerShell |
| Cluster login node `cyberserver1head.csit.local` | `git pull`, `make_slurm`, `sbatch`, export | bash, over ssh |

Code travels by git (the repo is public, so the clone needs no token); results travel as one archive per export.
Never plan (`plan.py`) on the cluster: manifests come from the personal laptop, and a modified tracked file makes
`run_one.py` refuse to run.

Replace `<you>` with your RMIT ID throughout.

## 1. One-time setup (≈ 1 h, mostly downloads)

School laptop PowerShell, VPN on:

```powershell
ssh <you>@cyberserver1head.csit.local
```

Then on the cluster:

```bash
# 1.1 code
git clone https://github.com/SRMID4CS/censor.git ~/censor && cd ~/censor && git checkout vm-alpha-FedCola

# 1.2 what the cluster has (conda? internet on login and compute nodes? quota? node names) — one 5-min srun
bash scripts/setup/cluster_checks.sh 2>&1 | tee ~/cluster_checks.txt

# 1.3 conda (only if 1.2 says "no conda")
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/mc.sh && bash ~/mc.sh -b -p ~/miniconda3 && rm ~/mc.sh
#   if conda later stops on "Terms of Service":
#   ~/miniconda3/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main --channel https://repo.anaconda.com/pkgs/r

# 1.4 env (~6 GB, torch 2.9.1 + CUDA 12.6 for the A40); ends with a CPU self-test
bash scripts/setup/setup_env.sh --spec cu12

# 1.5 GPU self-test on the A40 node
srun --partition=cybersecurity --qos=low_gpu --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=00:10:00 \
     ~/miniconda3/envs/censor/bin/python scripts/setup/selftest.py

# 1.6 shell profile: every later login gets the env and the roots
cat >> ~/.bashrc <<'EOF'
export CENSOR_ASSETS=~/censor_assets CENSOR_DATA_ROOT=~/censor_data/ CENSOR_OUTPUT_ROOT=~/censor_runs
eval "$(~/miniconda3/bin/conda shell.bash hook)" && conda activate censor
EOF
source ~/.bashrc

# 1.7 model weights (2.6 GB; ends with an OFFLINE check) and data (0.5 GB), then prove the data equals the laptop's
bash scripts/setup/fetch_assets.sh --to ~/censor_assets
bash scripts/setup/fetch_data.sh --root ~/censor_data/
bash scripts/setup/fetch_data.sh --root ~/censor_data/ --verify-only --against ~/censor/env/data_checksums.laptop.sha256
```

**If the login node has no internet** (1.2 shows FAIL for huggingface / pypi), steps 1.4 and 1.7 cannot download. For
1.7, carry a bundle instead:

1. Personal laptop (WSL):

   ```bash
   export CENSOR_ASSETS=~/censor_assets CENSOR_DATA_ROOT=/mnt/d/repos/censor/data/
   bash scripts/setup/pack_bundle.sh /mnt/d/censor_bundle.tar
   ```

   This is about 3.1 GB. Move it to the school laptop.
2. School laptop:

   ```powershell
   scp $HOME\Downloads\censor_bundle.tar <you>@cyberserver1head.csit.local:
   ```

3. Cluster:

   ```bash
   bash scripts/setup/unpack_bundle.sh ~/censor_bundle.tar ~/bundle
   mv ~/bundle/censor_assets ~/censor_assets && mv ~/bundle/data ~/censor_data && rmdir ~/bundle && rm ~/censor_bundle.tar
   ```

For 1.4 without internet, stop and bring `cluster_checks.txt` back first.

Bring `~/cluster_checks.txt` back with the S0 archive (step 2.4): it fills the `OWNER` fields of the profile.

## 2. Test: S0 (15 tiny jobs, ≈ 15–30 min plus queue)

```bash
cd ~/censor && git pull
python scripts/exp/make_slurm.py --exp S0 --machine cyberserver1     # -> slurm/S0_cyberserver1.{sbatch,keys}
sbatch slurm/S0_cyberserver1.sbatch                                  # prints the job id
```

2.1 Watch it (any time, from the login node):

| Command | Shows |
|---|---|
| `squeue -u $USER` | array tasks: R = running; PD = pending, with the reason |
| `python scripts/exp/status.py --exp S0 --machine cyberserver1` | done / running / failed / pending, GPU-h used, an estimate of what is left |
| `ls -t slurm/logs/ \| head` | the newest log files |
| `tail -f slurm/logs/S0_cyberserver1_<jobid>_<task>.out` | one task's log (Ctrl-C to stop watching) |
| `sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS` | finished tasks: state, time, memory |
| `srun --jobid <jobid> --overlap nvidia-smi` | the GPU of a running task |
| `scancel <jobid>` | stop everything; a resubmit skips DONE keys (and killed ones for 24 h: see §3) |

2.2 If a task fails: `grep -n "Error\|Traceback" slurm/logs/S0_cyberserver1_<jobid>_*.out`. A job that stays PD with
`QOSMaxTRES…` asks for more than the QoS allows (`make_slurm` already refuses this). Pending with `Priority` /
`Resources` means waiting for the GPU, which is normal.

2.3 Quick look on the cluster (writes only untracked files):

```bash
python scripts/exp/collect.py --local cyberserver1
python scripts/exp/aggregate.py --exp S0 --registry results/registry_cyberserver1.csv --out-dir results/agg_local
```

2.4 Export, then bring it home (§4). Also send `~/cluster_checks.txt`; from S0's per-step time I set the A40 estimate.

## 3. Run: X02 (critical path; split by dataset with the laptop)

The cluster runs X02 COCO, then Flickr (60 jobs each). The laptop runs CIFAR. With this split, every cell runs on one
GPU type.

```bash
cd ~/censor && git pull
python scripts/exp/make_slurm.py --exp X02 --machine cyberserver1 --filter dataset=coco
sbatch slurm/X02_cyberserver1.sbatch
```

- One array task = 2 jobs packed on the A40, about 2 h at laptop speed. There are 30 tasks, run one at a time (the QoS
  allows 1 GPU per user), so about 60 h for COCO at laptop speed. S0 gives the real A40 speed.
- **Generate Flickr only after COCO has left the queue** (`squeue -u $USER` is empty). `make_slurm` rewrites the same
  `slurm/X02_cyberserver1.{sbatch,keys}` files, and tasks that have not started yet read the keys file. Then:

  ```bash
  python scripts/exp/make_slurm.py --exp X02 --machine cyberserver1 --filter dataset=flickr && sbatch slurm/X02_cyberserver1.sbatch
  ```

- A task killed by the 23.5 h limit, `scancel` or a node fault: generate and submit again with the same command. DONE
  and FAILED keys are skipped. A killed job leaves a `RUNNING` marker, which counts as running, and is skipped, until
  it is 24 h old (the profile's `max_wall_hours`); after that `status.py` shows it as `stale` and a resubmit reruns it.
  To rerun it sooner, delete that one marker: `rm ~/censor_runs/runs/<run_key>/RUNNING`. The key is in the task log.
- `status.py --exp X02` counts the whole manifest, so the laptop's CIFAR share shows as `pending` on the cluster.
- If `sbatch` refuses a 30-task array (`QOSMaxSubmitJobPerUserLimit`), add `--shard 1/2` and later `--shard 2/2`.
- Optional, needs an owner decision (PHASE2 §4): pack 3–4 jobs per A40 with `--pack 4`. Peak GPU memory is about 2.9 GB
  per job. CPU (8) and RAM (32 GB) are QoS totals, so compare S0 throughput first.

## 4. Results home (any time; exporting again is safe, importing is idempotent)

Cluster:

```bash
python scripts/exp/export_results.py --machine cyberserver1 --exp X02     # -> ~/censor_export/cyberserver1_<date>_X02.tar.gz
ls -t ~/censor_export | head -1
```

School laptop PowerShell:

```powershell
scp <you>@cyberserver1head.csit.local:censor_export/<archive> $HOME\Downloads\
```

Move the archive to the personal laptop (OneDrive, USB or e-mail). The archive holds only small files: result.json
and PNGs, about 0.2 MB per job.

Personal laptop (WSL, in `/mnt/d/repos/censor`):

```bash
~/miniconda3/envs/censor/bin/python scripts/exp/import_results.py /mnt/c/Users/<user>/Downloads/<archive>   # merges + rebuilds registry.csv
~/miniconda3/envs/censor/bin/python scripts/exp/aggregate.py --exp X02
```

## 5. Housekeeping

- Quota: 100 GB. The env is about 6 GB, assets 2.6 GB, data 0.5 GB; runs are about 2.6 MB per job (about 6 GB for the
  whole plan). Check with `du -sh ~/censor_runs ~/miniconda3 ~/censor_assets`.
- New code or manifests: push from the personal laptop, then `git pull` on the cluster before `make_slurm`. Do not
  pull while an array is running: tasks start from the checkout as it is at their start, and a new CODE_VERSION
  changes the run keys.
