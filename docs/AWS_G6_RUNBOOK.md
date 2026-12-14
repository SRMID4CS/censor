# AWS g6 runbook (g6.2xlarge and g6.12xlarge): set up → test → run → watch → bring results home

Both machines have the same GPU type and use the same commands. `$M` below is the machine's name in
`configs/machines.yaml`; it is also the name of its work list in `experiments/queues/`.

| | g6.2xlarge | g6.12xlarge |
|---|---|---|
| **`$M`** | `aws_g6_2x` | `aws_g6_12x` |
| GPU / vCPU / RAM | 1 × L4 / 8 / 32 GiB | 4 × L4 / 48 / 192 GiB |
| vCPU quota needed (§1) | 8 | 48 (56 for both machines at once) |
| `ssh` name (§1) | `censor-aws-2x` | `censor-aws` |
| on demand, us-east-1 | ≈ $0.98/h | ≈ $4.60/h |
| jobs side by side at the start (2 per GPU) | 2 | 8 |
| work list | 120 jobs: X02 and the X13 baselines on COCO | 254 jobs: X02 and the X13 baselines on Flickr + CIFAR, X16P |
| time and cost **if an L4 = the laptop GPU** (not measured yet) | ≈ 104 h, ≈ $102 | ≈ 55 h, ≈ $255 |

**They bill by the hour from launch until you stop them**, idle or not; other regions cost more. §3 stops the machine by
itself when the work is done.

## 1. Launch and connect (once per machine)

In the AWS console:

1. **Quota** (do this first, it can take a day): Service Quotas → Amazon EC2 → *Running On-Demand G and VT instances* must
   be at least the number in the table, in your region.
2. **Launch instance**:
   - AMI: *Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)*, which brings the NVIDIA driver.
   - Type: `g6.2xlarge` or `g6.12xlarge`. Key pair: create one and download the `.pem` (one key can serve both).
   - Network: allow SSH from *My IP* only.
   - Storage: root volume **200 GB gp3** (100 GB is enough for the g6.2xlarge). Everything lives there, because the
     instance's own NVMe disks are wiped when it stops.
   - Advanced details → Shutdown behavior: **Stop** (not Terminate).

On the personal laptop, in WSL (for the g6.12xlarge write `Host censor-aws`; results are fetched through this name):

```bash
mkdir -p ~/.ssh && chmod 700 ~/.ssh
cp /mnt/c/Users/<user>/Downloads/<key>.pem ~/.ssh/censor-aws.pem && chmod 600 ~/.ssh/censor-aws.pem
cat >> ~/.ssh/config <<'CFG'
Host censor-aws-2x
  HostName <public IPv4 of the instance>
  User ubuntu
  IdentityFile ~/.ssh/censor-aws.pem
  ServerAliveInterval 60
CFG
chmod 600 ~/.ssh/config
ssh censor-aws-2x nvidia-smi                           # must list 1 x NVIDIA L4 (g6.12xlarge: 4)
```

The public IP changes at every stop / start: update `HostName` then (or attach an Elastic IP).

## 2. Set up and test (≈ 1 h)

`ssh` into the machine, then always work inside `tmux`, so jobs survive a lost connection (`Ctrl-b d` leaves it running,
`tmux attach` returns):

```bash
echo 'export M=aws_g6_2x' >> ~/.bashrc && source ~/.bashrc                     # g6.12xlarge: aws_g6_12x
tmux new -s censor
git clone -b vm-alpha-FedCola https://github.com/SRMID4CS/censor.git ~/censor && cd ~/censor
bash scripts/setup/bootstrap.sh $M 2>&1 | tee -a ~/bootstrap.log               # again after any failure: it resumes
source ~/.bashrc
```

It must end with `[selftest] ALL PASS`. Then the test experiment and the packing measurement (≈ 15 min each on one GPU):

```bash
python scripts/exp/run_local.py --exp S0 --machine $M
python scripts/exp/status.py --exp S0 --machine $M --detail                    # done 15, failed 0
bash scripts/bench/pack_curve.sh 1 2 3 4 2>&1 | tee ~/pack_curve.txt           # how many jobs per GPU?
```

Use the count N per GPU where `MACHINE … steps/s` stops growing (by less than ≈ 5 %; with equal speed the smaller one).
The profile starts at 2 per GPU; for another N pass `--parallel` **GPUs × N** in §3 (g6.2xlarge: N, g6.12xlarge: 4 × N).

## 3. Run

```bash
cd ~/censor && git pull
python -u scripts/exp/run_local.py --queue $M --machine $M 2>&1 | tee -a ~/queue.log ; sudo shutdown -h +15
```

- The jobs run in the order of the queue file; a free slot takes the next job at once.
- An L4 may well be slower than the laptop GPU: after the first ~10 jobs, read "left … h" in `status.py` and decide
  whether to go on.
- When the queue ends, **for any reason**, the machine stops 15 minutes later and the GPU bill with it. To keep it on:
  `sudo shutdown -c`. The disk and all results stay (a stopped 200 GB volume costs about $16 a month).
- After a crash or a reboot: the same command again. Finished jobs are skipped, interrupted ones start again.

## 4. Watch

| Command | Shows |
|---|---|
| `python scripts/exp/status.py --queue $M --machine $M --detail` | done / running / failed per step, time left; each running or failed job with its GPU, log file and last line |
| `tail -f ~/queue.log` | one line per finished job |
| `tail -f ~/censor_runs/runs/<key>/run.log` | one job's own log |
| `nvidia-smi` / `htop` | every GPU in use? CPU and memory |

| To | Do |
|---|---|
| stop after the jobs now running | `touch ~/censor_runs/STOP` (remove it before the next start) |
| stop now | `Ctrl-C` in the tmux window, then `sudo shutdown -c` if you want the machine to stay on |
| run failed jobs again | read their `run.log` first, then §3 with `--retry-failed` |

## 5. Bring the results home (any time, also while jobs run)

Personal laptop, WSL, in `/mnt/d/repos/censor` with the `censor` env:

```bash
M=aws_g6_2x                                            # or aws_g6_12x
bash scripts/exp/sync_back.sh $M                       # copies only new small files, rebuilds registry.csv
python scripts/exp/status.py --queue $M
python scripts/exp/aggregate.py --exp X02
```

Run it at least daily. If the machine has already stopped itself: start it in the console, update `HostName`, sync, stop.

## 6. New work, and the end

- New work or code: plan, edit the queue file, commit and push on the personal laptop; `git pull` on AWS when nothing
  is running; §3 again.
- When everything is home (`status.py --queue $M` on the laptop shows all done): **terminate** the instance in the
  console. That deletes the disk, including the full run folders.
