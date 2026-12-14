# AWS g6.12xlarge runbook: set up → test → run → watch → bring results home

Machine: 4 × L4 (24 GB), 48 vCPU, 192 GiB RAM, no scheduler. Profile: `configs/machines.yaml: aws_g6_12x`. Work list:
`experiments/queues/aws_g6_12x.queue`. Cluster: `docs/CYBERSERVER1_RUNBOOK.md`.

**It bills by the hour from launch until you stop it**, idle or not: ≈ $4.60/h on demand in us-east-1, more in other
regions (check yours). §3 stops it by itself when the work is done.

## 1. Launch and connect (once)

In the AWS console:

1. **Quota** (do this first, it can take a day): Service Quotas → Amazon EC2 → *Running On-Demand G and VT instances* must
   be at least **48** (vCPUs) in your region.
2. **Launch instance**:
   - AMI: *Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)*, which brings the NVIDIA driver.
   - Type: `g6.12xlarge`. Key pair: create one and download the `.pem`.
   - Network: allow SSH from *My IP* only.
   - Storage: root volume **200 GB gp3**. Everything lives there, because the instance's own NVMe disks are wiped when it
     stops.
   - Advanced details → Shutdown behavior: **Stop** (not Terminate).

On the personal laptop, in WSL:

```bash
mkdir -p ~/.ssh && chmod 700 ~/.ssh
cp /mnt/c/Users/<user>/Downloads/<key>.pem ~/.ssh/censor-aws.pem && chmod 600 ~/.ssh/censor-aws.pem
cat >> ~/.ssh/config <<'CFG'
Host censor-aws
  HostName <public IPv4 of the instance>
  User ubuntu
  IdentityFile ~/.ssh/censor-aws.pem
  ServerAliveInterval 60
CFG
chmod 600 ~/.ssh/config
ssh censor-aws nvidia-smi                              # must list 4 x NVIDIA L4
```

The public IP changes at every stop / start: update `HostName` then (or attach an Elastic IP).

## 2. Set up and test (≈ 45 min)

`ssh censor-aws`, then always work inside `tmux`, so jobs survive a lost connection (`Ctrl-b d` leaves it running,
`tmux attach` returns):

```bash
tmux new -s censor
git clone -b vm-alpha-FedCola https://github.com/SRMID4CS/censor.git ~/censor && cd ~/censor
bash scripts/setup/bootstrap.sh aws_g6_12x 2>&1 | tee -a ~/bootstrap.log       # again after any failure: it resumes
source ~/.bashrc
```

It must end with `[selftest] ALL PASS`. Then the test experiment, spread over the 4 GPUs:

```bash
python scripts/exp/run_local.py --exp S0 --machine aws_g6_12x
python scripts/exp/status.py --exp S0 --machine aws_g6_12x --detail            # done 15, failed 0
bash scripts/bench/pack_curve.sh 1 2 3 4                                       # ~15 min: how many jobs per GPU?
```

Use the count N per GPU where `MACHINE … steps/s` stops growing (by less than ≈ 5 %; with equal speed the smaller one).
The profile starts at 2 per GPU = 8 jobs; for another N pass `--parallel` **4 × N** in §3.

## 3. Run

```bash
cd ~/censor && git pull
python -u scripts/exp/run_local.py --queue aws_g6_12x --machine aws_g6_12x 2>&1 | tee -a ~/queue.log ; sudo shutdown -h +15
```

- 254 jobs, in the order of the queue file: X02 on Flickr and CIFAR, X16P, then the X13 baselines on Flickr and CIFAR.
- 8 jobs at a time, 2 per GPU; a free slot takes the next job at once.
- If an L4 is as fast as the laptop GPU, this takes about 55 h, or $255 at $4.60/h. An L4 may well be slower: after the
  first ~10 jobs, read "left … h at 8 at a time" in `status.py` and decide whether to go on.
- When the queue ends, **for any reason**, the machine stops 15 minutes later and the GPU bill with it. To keep it on:
  `sudo shutdown -c`. The disk and all results stay (the stopped volume costs about $16 a month).
- After a crash or a reboot: the same command again. Finished jobs are skipped, interrupted ones start again.

## 4. Watch

| Command | Shows |
|---|---|
| `python scripts/exp/status.py --queue aws_g6_12x --machine aws_g6_12x --detail` | done / running / failed per step, time left; each running or failed job with its GPU, log file and last line |
| `tail -f ~/queue.log` | one line per finished job |
| `tail -f ~/censor_runs/runs/<key>/run.log` | one job's own log |
| `nvidia-smi` / `htop` | all 4 GPUs in use? CPU and memory |

| To | Do |
|---|---|
| stop after the jobs now running | `touch ~/censor_runs/STOP` (remove it before the next start) |
| stop now | `Ctrl-C` in the tmux window, then `sudo shutdown -c` if you want the machine to stay on |
| run failed jobs again | read their `run.log` first, then §3 with `--retry-failed` |

## 5. Bring the results home (any time, also while jobs run)

Personal laptop, WSL, in `/mnt/d/repos/censor` with the `censor` env:

```bash
bash scripts/exp/sync_back.sh aws_g6_12x                                       # copies only new small files, rebuilds registry.csv
python scripts/exp/status.py --queue aws_g6_12x
python scripts/exp/aggregate.py --exp X02
```

Run it at least daily. If the machine has already stopped itself: start it in the console, update `HostName`, sync, stop.

## 6. New work, and the end

- New work or code: plan, edit the queue file, commit and push on the personal laptop; `git pull` on AWS when nothing
  is running; §3 again.
- When everything is home (`status.py --queue aws_g6_12x` on the laptop shows all done): **terminate** the instance in the
  console. That deletes the disk, including the full run folders.
