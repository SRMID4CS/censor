# prep_experiments — Phase B report (run infrastructure)

**Base** 407af28 (Phase A) + this phase's working tree. **Done criterion** (feature doc): S0 runs, syncs and aggregates
on the laptop **and** on one RMIT Slurm machine. Laptop: **done** (below). CYBERSERVER1: the commands are in §3;
needs your profile values (§4) and one run by you (I cannot reach the cluster).

## 1. What exists now

| piece | files | status |
|---|---|---|
| B1 environments | `env/censor-cu12.yml` (torch 2.9.1 + CUDA 12.6: A100 / A40 / A5000 / 4090 / L4 / T4 / 2080 Ti / 1080 Ti), `env/censor-cu128-nightly.yml` (laptop), `env/requirements-common.txt` (every other package pinned to the laptop's versions), `scripts/setup/setup_env.sh` (picks the spec from `nvidia-smi` compute capability, installs, writes `env/lock/<host>_pip_freeze.txt`, runs the self-test), `scripts/setup/selftest.py` | laptop self-test ALL PASS (offline); cu12 spec untested here (sm_120 needs cu128) |
| B2 assets | `scripts/setup/fetch_assets.sh --to DIR` (BERT, CLIP ViT-B/32, ViT-S weights, BLEU / ROUGE modules, VGG / Alex, BigGAN-deep-256; then an OFFLINE self-test), `scripts/setup/env.sh` (points HF / torch / BigGAN at `$CENSOR_ASSETS`, hubs offline). Code: `inversefed/porting.py` reads BigGAN from `$CENSOR_BIGGAN_DIR` when set (unset = unchanged) | laptop: `~/censor_assets`, 2.6 GB, offline ALL PASS |
| B2 data | `scripts/setup/fetch_data.sh --root DIR` (COCO / Flickr30k test-split subset, 256 images each = test indices 0..1279: N_EVAL 20, proxy ids and the 100-target backlog; CIFAR-100; `data_checksums.sha256`; `--verify-only [--against FILE]`), `pack_bundle.sh` / `unpack_bundle.sh`. **B49 fixed**: CIFAR's root is `CENSOR_DATA_ROOT` (unset = the old `N/A`) | laptop `data/`: 524 files checksum OK, 521 MB |
| B3 machines | `configs/machines.yaml` (laptop, **cyberserver1** primary and the only RMIT cluster available, aws_g6 / aws_g4 secondary; QoS caps from `docs/RMIT_GPU_ACCESS.md`), `configs/paths/cluster.yaml` (env roots, no defaults). B51: victims by preset, `model=fedcola_d6 \| resnet18_full_d6 \| fedcola_d12` | ssh_host is OWNER (§4) |
| B4 defs → manifest | `experiments/defs/S0.yaml`; `scripts/exp/plan.py` → `experiments/manifests/<XID>.csv`; run key = sha256 of the resolved config (minus path keys) + FedCola argv + `src/version.CODE_VERSION`; equal jobs in two experiments share one key and run once | S0: 15 jobs, 15 keys |
| B5 runners | `run_local.py` (N parallel, `--filter`, `--limit`, `--shard i/N`), `make_slurm.py` (job array, 2 jobs per GPU per array task, QoS / partition / wall from the profile), `run_one.py` (claim → run → `result.json`; RUNNING / DONE / FAILED markers; refuses a dirty tree unless `--allow-dirty`; re-checks the key before running) | laptop: S0 15/15; rerun skips 15/15 |
| B6 records | `<output_root>/runs/<key>/export/result.json` (≈ 2.2 kB: key, experiments, commit + dirty, machine, GPU, torch, env-lock hash, config essentials, true-gradient sha256 + norm, final + early-stop metrics, text metrics, stop steps, wall, peak memory, PNG paths), `collect.py` → `results/registry.csv`, `status.py` | |
| B7 sync | `sync_back.sh <machine> [--exp X]` (rsync of markers + `export/` only, then collect), `sync_code.sh <machine> [commit]` (fetch + checkout on the machine; never pushes) | laptop: 15 runs = 2.7 MB |
| B8 aggregation | `aggregate.py` (per cell mean / sd / bootstrap 95 % CI; paired Wilcoxon + win rate per `compare` entry; refuses mixed code versions in a cell and mismatched true gradients in a pair; warns on mixed GPU types), `tables.py --table VIII` (paper layout, mean ± sd, bold best, † p < 0.05) | S0: 15 cells, 9 paired comparisons, `paper_tables/table_VIII_S0.tex` |

Not in this phase: `figures.py` (its trajectory / sensitivity figures need F1 traces, Phase C) and the other paper
table layouts (added with their experiments).

## 2. S0 on the laptop [ran]

`python scripts/exp/run_local.py --exp S0 --machine laptop --parallel 2` → 15/15 DONE in 0.17 GPU-h (5 attacks × COCO /
Flickr / CIFAR × target 10, tiny budgets). `sync_back.sh laptop` → 15 results; `aggregate.py` → 9 comparisons, the V4
true-gradient check passed for every pair; `tables.py --table VIII`. Rerunning `run_local.py` skips all 15. Records are
flagged `dirty: true` (run before this phase was committed). Tests: `tests/exp/test_exp_tools.py` (7: expansion, run
keys incl. path-blindness and CODE_VERSION, selection / shards, markers, aggregation + refusals, profiles, Slurm script).

## 3. CYBERSERVER1: the exact steps (one time, then S0)

Facts: `docs/RMIT_GPU_ACCESS.md` (owner 2026-12-10). Login node `cyberserver1head.csit.local` (VPN /
MyDesktop, no GPU, no sudo); GPU node cyberserver1 = 2 × A40 48 GB; partition `cybersecurity`; every GPU job via Slurm
with an explicit `--qos`; 100 GB home quota. The profile (`configs/machines.yaml: cyberserver1`) now holds these;
`make_slurm.py` requests 1 GPU, 8 CPU, 32 GB, 23:30 h per array task under `low_gpu` (2 attacks packed on the GPU),
throttles the array to 1 task at a time (1 GPU per user), and refuses any request above the QoS caps.

Three machines (owner 2026-12-10): the **personal laptop** (RTX 5070 Ti, WSL: code, planning, local runs, final
aggregation, `git push`; no VPN, so it never reaches the cluster); the **school laptop** (Windows + VPN, PowerShell
only, no `.sh`): only Windows' built-in `ssh` / `scp`, typed as one-liners; the **cluster** (Linux: every script runs
there). Code travels by git, results by one archive per export.

```text
PERSONAL LAPTOP (WSL)                     SCHOOL LAPTOP (PowerShell, VPN)            CYBERSERVER1 login node (bash)
git push origin vm-alpha-FedCola   --->   ssh <you>@cyberserver1head.csit.local --> git pull; plan / make_slurm / sbatch
                                                                                     ... jobs run ...
                                                                                     python scripts/exp/export_results.py ...
import_results.py <archive>   <---  move file  <---  scp <you>@...:censor_export/<archive> $HOME\Downloads\
aggregate.py / tables.py
```

**One time, on the cluster** (from the school laptop: `ssh <you>@cyberserver1head.csit.local`, then type):
```bash
git clone https://github.com/SRMID4CS/censor.git ~/censor && cd ~/censor && git checkout vm-alpha-FedCola
bash scripts/setup/cluster_checks.sh 2>&1 | tee ~/cluster_checks.txt     # conda, internet, nodes, quota (+1 short srun)
# no conda?  wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh && bash Miniconda3-latest-Linux-x86_64.sh -b -p ~/miniconda3
bash scripts/setup/setup_env.sh --spec cu12                              # ~6 GB env; CPU self-test on the login node
srun --partition=cybersecurity --qos=low_gpu --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=00:10:00 \
     ~/miniconda3/envs/censor/bin/python scripts/setup/selftest.py     # GPU self-test on the A40 node
eval "$(~/miniconda3/bin/conda shell.bash hook)" && conda activate censor
bash scripts/setup/fetch_assets.sh --to ~/censor_assets                  # 2.6 GB, ends with an OFFLINE self-test
bash scripts/setup/fetch_data.sh --root ~/censor_data/                   # 0.5 GB; then the same files as the laptop?
bash scripts/setup/fetch_data.sh --root ~/censor_data/ --verify-only --against ~/censor/env/data_checksums.laptop.sha256
```
(No internet on the cluster: `fetch_assets.sh` / `fetch_data.sh` on the personal laptop, `pack_bundle.sh`, carry the
tarball via the school laptop with `scp`, `unpack_bundle.sh` on the cluster.)

**Each experiment, on the cluster** (`ssh` from the school laptop):
```bash
cd ~/censor && git pull && conda activate censor
python scripts/exp/make_slurm.py --exp S0 --machine cyberserver1 && sbatch slurm/S0_cyberserver1.sbatch
squeue -u $USER;  python scripts/exp/status.py --exp S0 --machine cyberserver1
python scripts/exp/collect.py --local cyberserver1 && \
python scripts/exp/aggregate.py --exp S0 --registry results/registry_cyberserver1.csv --out-dir results/agg_local   # quick look
python scripts/exp/export_results.py --machine cyberserver1 --exp S0      # -> ~/censor_export/cyberserver1_<date>_S0.tar.gz
```
**School laptop, PowerShell** (one line): `scp <you>@cyberserver1head.csit.local:censor_export/<archive> $HOME\Downloads\`
— then move the archive to the personal laptop (OneDrive / USB / e-mail).
**Personal laptop:** `python scripts/exp/import_results.py <archive>` (merges, rebuilds `results/registry.csv`), then
`aggregate.py --exp S0` and `tables.py --table VIII --exp S0`. The manifests (`experiments/manifests/`) are planned on the
personal laptop and committed, so the cluster runs exactly the same run keys; the quick look on the cluster writes only
untracked files (`results/registry_<machine>.csv`, `results/agg_local/`), so its checkout stays clean for `run_one.py`.

No internet on compute nodes is fine: every job sources `scripts/setup/env.sh` (offline hubs, `$CENSOR_ASSETS`).
Each job is one target and restarts from scratch if resubmitted (the DONE / RUNNING markers skip finished keys), so
the 24 h limit needs no in-run checkpointing as long as one job (2 packed per task) stays < 23.5 h; S0 on the A40
gives the per-step time to check this for the full budgets (X01).

## 4. Needed from you, and one capacity flag

1. Change the home paths for cyberserver1 in `configs/machines.yaml` if you want them elsewhere (default `~/censor`, `~/censor_data/`, `~/censor_runs`, `~/censor_assets`).
2. Run §3 and bring back `cluster_checks.txt` (scp, like an export) + the S0 export archive; I then add the machine notes to the runbook.
3. **Capacity (flag, decide after X01):** the QoS caps give **1 GPU at a time** (`low_gpu` / `job_array` / `lng_job`;
   2 only under `hig_gpu`, max 2 jobs). The review's estimate for X13 alone was ≈ 190 GPU-h per dataset for 10 targets
   on the laptop; at N_EVAL = 20 that is ≈ 1140 GPU-h for 3 datasets, ≈ 830 h ≈ 35 days on one GPU with 2 attacks
   packed (×1.37), before the X01 budget calibration. With the laptop running in parallel ≈ 17 days. The 9 Jan deadline
   is 30 days away and X13 is one of nine planned experiments. Levers: X01 shorter budgets (R2), `hig_gpu` (2 GPUs; your
   doc reserves it for jobs that need 2 GPUs), the resource-request email (supervisor approval), N_EVAL 10 for
   secondary experiments, fewer restarts. The A40 time per step from S0 makes this estimate concrete.
