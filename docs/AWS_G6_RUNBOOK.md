# Runbook: alpha, beta, gamma (AWS g6.2xlarge) and the laptop

Plan, hours and phase 2: `EXPERIMENTS.md` §0.2. Work lists: `experiments/queues/<name>.queue`.

| Name | Machine | Phase 1 work | Jobs | Hours (estimate) |
|---|---|---|---|---|
| **alpha** (set up 2026-12-15) | g6.2xlarge: 1 × L4, 8 vCPU, 32 GiB | COCO: X02, then the X13 baselines | 120 | ≈ 78 |
| **beta** | the same | Flickr: the same | 120 | ≈ 78 |
| **gamma** | the same | CIFAR: the same | 120 | ≈ 78 |
| **laptop** | RTX 5070 Ti, WSL | X16P (20/20 done 2026-12-15, 18.8 h) | 0 | free |

Each AWS machine costs ≈ $0.98/h (us-east-1) **from launch until it stops**, idle or not. The run command in §3 stops it
when its work is done.

## Order of work

1. alpha: §3 now (first the two lines under "alpha").
2. beta and gamma: §1 → §2 → §3.
3. Laptop: §4.
4. All: §5 to watch, §6 once a day.
5. When X02 is done on all three (≈ 2 days): §7.

## 1. Launch and connect (beta, gamma)

In the AWS console:

1. **Quota**: Service Quotas → Amazon EC2 → *Running On-Demand G and VT instances* ≥ **24** vCPU for three machines (8
   each). Ask early, it can take a day.
2. **Launch instance**, as for alpha:
   - AMI *Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)*, type `g6.2xlarge`, alpha's key pair.
   - SSH from *My IP* only. Root volume ≥ **100 GB gp3** (the instance's own NVMe disk is wiped when it stops).
   - Advanced details → Shutdown behavior: **Stop** (not Terminate). Name it beta / gamma.

Only the **school laptop** reaches the machines, and it runs PowerShell only (no WSL, no `.sh`). Once, in PowerShell there
(skip what is already done for alpha; fill in the addresses):

```powershell
New-Item -ItemType Directory -Force $HOME\.ssh | Out-Null
Copy-Item $HOME\Downloads\<key>.pem $HOME\.ssh\censor-aws.pem
icacls $HOME\.ssh\censor-aws.pem /inheritance:r /grant:r "$($env:USERNAME):R"     # ssh refuses a key others can read
Add-Content -Encoding ascii $HOME\.ssh\config @'
Host censor-alpha
  HostName <public IPv4 of alpha>
Host censor-beta
  HostName <public IPv4 of beta>
Host censor-gamma
  HostName <public IPv4 of gamma>
Host censor-alpha censor-beta censor-gamma
  User ubuntu
  IdentityFile ~/.ssh/censor-aws.pem
  ServerAliveInterval 60
'@
foreach ($m in 'alpha', 'beta', 'gamma') { ssh censor-$m hostname }        # type yes once per machine; 3 names come back
Invoke-WebRequest https://raw.githubusercontent.com/SRMID4CS/censor/vm-alpha-FedCola/scripts/exp/fetch_results.ps1 -OutFile $HOME\fetch_results.ps1
```

The last line fetches the results script of §6 (download it again when it changes).

A machine gets a new public IP at every stop / start: update its `HostName` then.

## 2. Set up (beta, gamma; ≈ 30–45 min each)

`ssh censor-beta`, then (on gamma write `M=gamma`):

```bash
echo 'export M=beta' >> ~/.bashrc && source ~/.bashrc
tmux new -s censor                                                     # Ctrl-b d leaves it running, tmux attach returns
git clone -b vm-alpha-FedCola https://github.com/SRMID4CS/censor.git ~/censor && cd ~/censor
bash scripts/setup/bootstrap.sh $M 2>&1 | tee -a ~/bootstrap.log       # must print ALL PASS; after a failure: run it again
source ~/.bashrc
python scripts/exp/run_local.py --exp S0 --machine $M                  # 15 small jobs, ≈ 10 min
python scripts/exp/status.py --exp S0 --machine $M --detail            # done 15, failed 0
```

No packing test: alpha showed that 3 jobs side by side is best, and the profiles use it.

## 3. Run (alpha, beta, gamma)

**alpha** was set up under its first name, so change the name once. This is safe while its queue is running; if it is, leave
that worker alone and skip the run command below:

```bash
cd ~/censor && git pull
sed -i 's/export M=.*/export M=alpha/' ~/.bashrc && source ~/.bashrc && echo $M          # alpha
```

Then on every machine, inside `tmux`:

```bash
cd ~/censor
python -u scripts/exp/run_local.py --queue $M --machine $M 2>&1 | tee -a ~/queue.log ; sudo shutdown -h +15
```

- 3 jobs at a time; a free place takes the next job at once. A job of the main type takes ≈ 3 h.
- When the list ends, **for any reason**, the machine stops 15 minutes later. To keep it on: `sudo shutdown -c`.
- After a crash or a stop: the same command again. Finished jobs are skipped, interrupted ones start again.

## 4. Run (laptop)

WSL, inside `tmux`. Keep the laptop plugged in and stop Windows from sleeping (PowerShell:
`powercfg /change standby-timeout-ac 0`; afterwards the same with `30`). One job at a time (≈ 55 min each): two real
GAN jobs fill the 12 GB card and run slower together than one alone.

```bash
cd /mnt/d/repos/censor && conda activate censor
python -u scripts/exp/run_local.py --queue laptop --machine laptop
```

While it runs, do not change or pull code in this checkout: its next jobs would refuse to start (then: commit, and run the
command again). Syncing results (§6) is fine.

## 5. Watch

| Where | Command | Shows |
|---|---|---|
| on a machine | `python scripts/exp/status.py --queue $M --machine $M --detail` | done / running / failed, hours left; each running or failed job with its log file and last line |
| on a machine | `tail -f ~/queue.log` | one line per finished job |
| on a machine | `tail -f ~/censor_runs/runs/<key>/run.log` | one job's own log |
| on a machine | `nvidia-smi` | GPU use and memory |
| on the school laptop | `ssh censor-beta tail -n 5 queue.log` | a quick look without logging in |

| To | Do, on that machine |
|---|---|
| stop after the jobs now running | `touch ~/censor_runs/STOP` (remove it before the next start) |
| stop now | `Ctrl-C` in the tmux window, then `sudo shutdown -c` if the machine should stay on |
| run failed jobs again | read their `run.log` first, then the run command with `--retry-failed` |

## 6. Bring the results home (daily, also while jobs run)

**School laptop**, PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File $HOME\fetch_results.ps1          # alpha, beta, gamma; or -Machines beta -Exp X02
```

Per machine it prints the export and its queue's TOTAL line, and puts one archive (≈ 0.3 MB a job) in
`Downloads\censor_results`. A stopped machine is reported and skipped. Carry that folder to the personal laptop (USB,
OneDrive, …), e.g. to `C:\Users\<user>\Downloads\censor_results`.

**Personal laptop**, WSL, in `/mnt/d/repos/censor` with the `censor` env:

```bash
bash scripts/exp/sync_back.sh laptop                                                  # the laptop's own runs
python scripts/exp/import_results.py /mnt/c/Users/<user>/Downloads/censor_results --aggregate X02 X13
for m in alpha beta gamma laptop; do python scripts/exp/status.py --queue $m | tail -1; done
```

Old archives can stay in the folder: importing one again changes nothing, and a newer one wins. `sync_back.sh alpha`
only prints this route (the machines have `ssh_host: none`).

If a machine stopped itself before its last fetch: start it in the console, update `HostName`, fetch, stop it again.

## 7. Phase 2

1. X02 done on alpha, beta and gamma → §6 → decide `clip_schedule` from `results/agg/X02_compare.csv`, and the defence
   levels from X16P.
2. On the personal laptop: replan the later experiments, write the phase 2 work lists, commit, push.
3. On each AWS machine, **when its phase 1 list has ended**: `git pull`, then the run command of §3 again.

## 8. Phase 3: X14 (batch size) and X15 (trained victims), after the mandatory runs

Before: on the personal laptop, `python scripts/exp/plan.py --exp X14` and `--exp X15` (after the X02 decision: the cxgia
keys change), commit, push. Work lists: `alpha_p3` (COCO: X15, X14 B = 4), `beta_p3` (Flickr: the same), `gamma_p3`
(X14 B = 8, both datasets). On each machine, **when its phase 2 list has ended**, in `tmux`:

```bash
cd ~/censor && git pull
# alpha (D=coco) and beta (D=flickr) only: the training images (≈ 1.5 GB), then the stand-in victim (≈ 1 h)
D=coco
python scripts/fetch_train_data.py --dataset $D
python -u scripts/train/train_victim.py --dataset $D 2>&1 | tee -a ~/train_$D.log      # partial.pt + converged.pt
# every machine
python -u scripts/exp/run_local.py --queue ${M}_p3 --machine $M 2>&1 | tee -a ~/queue.log ; sudo shutdown -h +15
```

The checkpoints land in `$CENSOR_ASSETS/victims/<model>/<dataset>/` and must stay on that machine: X15's cells read them
there, and each result records their sha256. Watch and fetch as in §5 / §6 (`fetch_results.ps1`, then
`import_results.py ... --aggregate X14 X15`). The first batch-8 jobs give the real cost: check `status.py --detail`.

When everything is home (§6 shows all done): **terminate** the instances in the console. That deletes their disks,
including the full run folders.
