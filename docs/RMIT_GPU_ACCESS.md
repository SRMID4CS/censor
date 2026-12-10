# RMIT GPU Server Access — Context for Claude Code

Read this before writing any job script, run command or experiment plan meant for the RMIT GPU servers.

## 1. What I have access to

- **Cluster:** Cyber Security Cluster only. I do NOT have access to SCT-GPU1 (A100s), SEG-GPU2 or the AI cluster.
- **Login node:** `cyberserver1head.csit.local` (IP: see your access email; not kept in the repo)
- **Username:** my RMIT ID (e-number or s-number)
- **Access:** SSH only. I connect through the RMIT VPN or RMIT MyDesktop. There is no web UI and no Jupyter service.
- **Privileges:** standard user. There's no sudo, so I can't install system packages.

## 2. Hardware (all GPUs are on compute nodes; the login node has none)

| Node | GPUs | CPUs | RAM |
|---|---|---|---|
| login node (cyberserver1head) | none | — | — |
| cyberserver1 | 2 × NVIDIA A40 (48 GB) | 32 | 128 GB |
| cyberstation1 | 1 × RTX 4090 (24 GB) | 24 | 64 GB |
| cyberstation2 | 1 × RTX 4090 (24 GB) | 24 | 64 GB |

- **Slurm partition:** `cybersecurity`
- **Storage quota:** 100 GB per user (home directory). Disk is tight, so keep datasets, checkpoints and caches small.

## 3. Hard rules

1. **Never run training or heavy compute on the login node.** Use the login node only to edit files, install packages, check syntax and submit jobs.
2. **Every GPU workload goes through Slurm.** Use `sbatch` for real runs and `srun` for short tests.
3. **Always set `--qos` explicitly.** The default QoS is `low_cpu`, which gives 0 GPUs.
4. **Design for the 24 h wall-time limit.** Checkpoint regularly and support `--resume`. The only exception is `lng_job`, which allows 48 h on 1 GPU, with at most 1 such job running at a time.
5. **Respect the 100 GB quota.** Write `HF_HOME`, `TORCH_HOME` and pip caches inside the project folder and clean them up. Save only the best and last checkpoints, not one per epoch.

## 4. QoS limits (Cyber Security Cluster)

MaxTRES is the **total per user across all running jobs**, not a per-job limit.

| QoS | Priority | Max wall | Per-user total | Max jobs/user |
|---|---|---|---|---|
| `low_cpu` (default) | 100 | 24 h | 8 CPU, 0 GPU, 16G | 20 |
| `med_cpu` | 80 | 24 h | 32 CPU, 0 GPU, 56G | 4 |
| `hig_cpu` | 60 | 24 h | 64 CPU, 0 GPU, 96G | 2 |
| `low_gpu` | 100 | 24 h | 8 CPU, **1 GPU**, 32G | 10 |
| `hig_gpu` | 60 | 24 h | 16 CPU, **2 GPU**, 64G | 2 |
| `job_array` | 40 | 24 h | 64 CPU, 1 GPU, 96G | 20 |
| `lng_job` | 20 | **48 h** | 24 CPU, 1 GPU, 64G | 1 |

What this means in practice:

- **I can use at most 2 GPUs at once,** and only with `hig_gpu`.
- **Sweeps run one GPU at a time.** Under `low_gpu` or `job_array`, parallel GPU jobs queue behind each other.
- **Request resources within the QoS caps,** or the job stays pending forever with reason `QOSMaxTRES...`.

To get more resources, email RMIT STEM Technical Services (address in your access email) with the subject "GPU Server Resource Request". Include the reason, the resources needed and the time frame. My supervisor has to approve it.

## 5. Templates

**Quick GPU sanity check:**
```bash
srun --partition=cybersecurity --qos=low_gpu --gres=gpu:1 --cpus-per-task=4 \
     --mem=16G --time=00:10:00 \
     python -c "import torch; print(torch.cuda.get_device_name(0))"
```

**Batch job (`run.sh`):**
```bash
#!/bin/bash
#SBATCH --job-name=exp
#SBATCH --partition=cybersecurity
#SBATCH --qos=low_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=23:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
##SBATCH --nodelist=<node>     # optional: pin A40 vs 4090 (check names with sinfo -N)

source ~/venvs/<env>/bin/activate
export HF_HOME=$PWD/.cache/hf
cd ~/<project>
python train.py --config configs/<exp>.yaml --resume
```

**Commands:**

- Submit a job: `sbatch run.sh`
- Check my jobs: `squeue -u $USER`
- Cancel a job: `scancel <jobid>`
- See finished jobs: `sacct -j <jobid>`
- See nodes and partitions: `sinfo -N -l`
- See one node's details: `scontrol show node <name>`

## 6. File transfer

Use `sftp`, `scp` or `rsync` over SSH to the login node, or `git clone` on the login node.

## 7. Not yet verified — check before relying on it

- Whether `module load`, conda or system CUDA is available. Check with `module avail; which conda; python3 --version`.
- Whether the login node and compute nodes have internet for pip and HuggingFace downloads. If they don't, download weights locally and upload them.
- The exact compute node hostnames for `--nodelist`. Check with `sinfo -N`.
- Whether there is any scratch or temp storage beyond home.

## 8. How Claude Code should work with this

- **Write Slurm scripts, not direct `python` launches,** for anything that uses a GPU or runs longer than a few minutes.
- **Default to `low_gpu` with 1 GPU.** Use `hig_gpu` only when a job truly needs 2 GPUs; for example, a model that doesn't fit in 48 GB. Use `lng_job` only for single runs that can't be split into 24 h chunks.
- **A40 (48 GB) vs 4090 (24 GB):** if a model or batch needs more than about 22 GB of VRAM, it must run on cyberserver1 (the A40s).
- **Flag before submitting** any plan that exceeds these limits or the 100 GB quota.