#!/usr/bin/env bash
# Run ONE short command on a GPU node from the login node, wait for it, and print its output.
#
#   bash scripts/setup/gpu_run.sh nvidia-smi
#   bash scripts/setup/gpu_run.sh --node cyberstation2.stemit.local nvidia-smi
#   bash scripts/setup/gpu_run.sh --time 01:00:00 --cpus 8 --mem 32 -- bash scripts/bench/pack_curve.sh 1 2 3 4
#
# Options: --machine (cyberserver1) --time (00:10:00) --cpus (2) --mem in GB (4) --node (the profile's nodelist).
# Account, partition and QoS come from configs/machines.yaml. The exit code is the command's own.
#
# Uses sbatch + a log file in the repo, not srun: on CYBERSERVER1 srun got a GPU but printed nothing (2026-12-14). Slurm
# itself only touches /tmp, the setting that worked there; the job enters the repo on its own.
set -euo pipefail
cd "$(dirname "$0")/../.."
M=cyberserver1; TIME=00:10:00; CPUS=2; MEM=4; NODE=""
while [ $# -gt 0 ]; do case "$1" in
  --machine) M=$2; shift 2;; --time) TIME=$2; shift 2;; --cpus) CPUS=$2; shift 2;; --mem) MEM=$2; shift 2;;
  --node) NODE=$2; shift 2;; --) shift; break;; -*) echo "unknown option $1"; exit 2;; *) break;; esac; done
[ $# -gt 0 ] || { echo "usage: gpu_run.sh [options] [--] command ..."; exit 2; }

# one field of the machine's profile, without PyYAML (cluster_checks.sh runs before there is an env)
field() {
  awk -v m="  $M:" -v k="$1:" 'index($0, m) == 1 {f = 1; next} /^  [a-z]/ {f = 0}
       f && $1 == k {gsub(/"/, "", $2); if ($2 !~ /^#/) print $2; exit}' configs/machines.yaml; }
PART=$(field partition); QOS=$(field qos); ACCT=$(field account); NODE=${NODE:-$(field nodelist)}
[ -n "$PART" ] && [ -n "$QOS" ] || { echo "machine '$M' has no partition / qos in configs/machines.yaml"; exit 2; }

REPO=$PWD; mkdir -p slurm/logs
LOG=$REPO/slurm/logs/gpu_run_$(date +%Y%m%d-%H%M%S)_$$.out; : > "$LOG"
CMD=$(printf '%q ' "$@")
echo "[gpu_run] waiting for a GPU (another shell: squeue -u $USER); log: $LOG"
rc=0
sbatch --wait --job-name=censor-gpu_run ${ACCT:+--account="$ACCT"} --partition="$PART" --qos="$QOS" --gres=gpu:1 \
  --cpus-per-task="$CPUS" --mem="${MEM}G" --time="$TIME" ${NODE:+--nodelist="$NODE"} \
  --chdir=/tmp --output=/tmp/censor_gpu_run_%j.out <<EOF || rc=$?
#!/bin/bash
for i in \$(seq 30); do [ -d "$REPO/scripts" ] && break; sleep 2; done
cd "$REPO" || exit 10
exec >> "$LOG" 2>&1 || exit 13
echo "[gpu_run] node \$(hostname), job \$SLURM_JOB_ID"
$CMD
EOF
sleep 2
cat "$LOG"
[ -s "$LOG" ] || echo "[gpu_run] no output: the job never reached the repo (exit 10 = cannot enter it, 13 = cannot write its log)"
[ "$rc" = 0 ] || echo "[gpu_run] FAILED, exit code $rc"
exit "$rc"
