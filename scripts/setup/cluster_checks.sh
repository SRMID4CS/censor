#!/usr/bin/env bash
# The "not yet verified" items of docs/RMIT_GPU_ACCESS.md §7, in one go. Run on the LOGIN node from the repo root:
#   bash scripts/setup/cluster_checks.sh 2>&1 | tee cluster_checks.txt
# The compute-node part uses one short srun (low_gpu, 1 GPU, 5 min). Send cluster_checks.txt back; nothing is installed.
set -u
say() { printf '\n=== %s\n' "$*"; }
net() { for u in https://huggingface.co https://pypi.org/simple/ https://download.pytorch.org/whl/cu126 https://s3.amazonaws.com; do
          printf '%-45s ' "$u"; curl -s -o /dev/null -m 10 -w '%{http_code}\n' "$u" || echo FAIL; done; }
say "login node: $(hostname)"; uname -r; python3 --version 2>&1
say "conda / modules"; command -v conda || ls -d ~/miniconda3 2>/dev/null || echo "no conda on PATH or in ~/miniconda3"
(module avail 2>&1 | head -40) || echo "no module command"
say "internet from the login node"; net
say "home quota and free space"; (quota -s 2>/dev/null || echo "no quota command"); df -h ~ | tail -1; du -sh ~ 2>/dev/null
say "scratch / tmp candidates"; for d in /scratch /scratch/$USER /tmp /local /data; do [ -d "$d" ] && df -h "$d" | tail -1 | sed "s|^|$d: |"; done
say "nodes and partitions"; sinfo -N -l 2>&1 | head -20
say "partitions and who may use them"; scontrol show partition 2>&1 | grep -E "PartitionName|AllowGroups|AllowAccounts|AllowQos|State="
say "my account and QoS"; sacctmgr -n show assoc user=$USER format=account%20,partition,qos%80 2>&1 | head
say "QoS limits"; sacctmgr show qos format=Name%12,Priority,MaxWall,MaxTRESPU%40,MaxJobsPU,MaxSubmitPU 2>&1 | head -20
say "queue right now"; squeue -o "%.10i %.9P %.10q %.8u %.2t %.10M %.6D %R" 2>&1 | head -20
say "compute node (srun, low_gpu, 1 GPU, 5 min)"
srun --account="${CENSOR_SLURM_ACCOUNT:-student}" --partition=cybersecurity --qos=low_gpu --gres=gpu:1 --cpus-per-task=2 --mem=4G --time=00:05:00 bash -c "
  echo node: \$(hostname); nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader
  $(declare -f net); echo '--- internet from the compute node'; net" 2>&1
