#!/usr/bin/env bash
# One command from a fresh clone to a machine that can run experiments. Every step is skipped when already done, so after
# a failure (a dropped connection, a full disk) just run it again.
#
#   bash scripts/setup/bootstrap.sh cyberserver1 2>&1 | tee -a ~/bootstrap.log      # on the LOGIN node
#   bash scripts/setup/bootstrap.sh aws_g6_12x   2>&1 | tee -a ~/bootstrap.log
#
# Steps: 1 miniconda (if there is none)  2 the env  3 model weights + offline check  4 data + the laptop's checksums
# 5 ~/.bashrc lines  6 GPU self-test (through srun on a Slurm machine). Paths come from configs/machines.yaml.
# Needs internet on this node and ~12 GB of disk.
set -euo pipefail
cd "$(dirname "$0")/../.."
M=${1:?usage: bootstrap.sh <machine of configs/machines.yaml>}
step() { printf '\n=== [bootstrap] %s  (%s)\n' "$*" "$(date +%H:%M:%S)"; }

step "1/6 conda"
CONDA=$HOME/miniconda3/bin/conda
if [ ! -x "$CONDA" ]; then
  curl -fsSL https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -o "$HOME/miniconda_installer.sh"
  bash "$HOME/miniconda_installer.sh" -b -p "$HOME/miniconda3"; rm "$HOME/miniconda_installer.sh"
fi
"$CONDA" --version
export PATH="$HOME/miniconda3/bin:$PATH"

step "2/6 env"
PY=$HOME/miniconda3/envs/censor/bin/python
if [ -x "$PY" ] && "$PY" -c "import torch, transformers, timm, lpips, evaluate, hydra, torchmultimodal" 2>/dev/null; then
  echo "env present"
else
  # the profile is read without PyYAML here (no env yet)
  SPEC=$(awk -v m="  $M:" 'index($0, m) == 1 {f = 1; next} /^  [a-z]/ {f = 0} f && $1 == "env_spec:" {print $2; exit}' configs/machines.yaml)
  [ -n "$SPEC" ] || { echo "no env_spec for machine '$M' in configs/machines.yaml"; exit 1; }
  bash scripts/setup/setup_env.sh --spec "$SPEC" --no-selftest
fi
eval "$("$PY" - "$M" <<'PY'
import shlex, sys
sys.path.insert(0, "scripts/exp")
import common
p = common.machine(sys.argv[1], need=("data_root", "output_root", "assets"))
e = common.machine_env(p)
for k in ("CENSOR_DATA_ROOT", "CENSOR_OUTPUT_ROOT", "CENSOR_ASSETS"):
    print(f"export {k}={shlex.quote(e[k])}")
print(f"SCHED={p['scheduler']} PART={p.get('partition', '')} QOS={p.get('qos', '')} ACCT={p.get('account') or ''}")
PY
)"
export PY

step "3/6 model weights -> $CENSOR_ASSETS"
if ! bash scripts/setup/fetch_assets.sh --to "$CENSOR_ASSETS" --verify-only > /dev/null 2>&1; then
  bash scripts/setup/fetch_assets.sh --to "$CENSOR_ASSETS"
else echo "present, offline check passed"; fi

step "4/6 data -> $CENSOR_DATA_ROOT"
SUMS=$PWD/env/data_checksums.laptop.sha256
if ! bash scripts/setup/fetch_data.sh --root "$CENSOR_DATA_ROOT" --verify-only --against "$SUMS" > /dev/null 2>&1; then
  bash scripts/setup/fetch_data.sh --root "$CENSOR_DATA_ROOT"
  bash scripts/setup/fetch_data.sh --root "$CENSOR_DATA_ROOT" --verify-only --against "$SUMS"
fi
echo "data identical to the laptop's"

step "5/6 ~/.bashrc"
if ! grep -q ">>> censor >>>" ~/.bashrc 2>/dev/null; then
  cat >> ~/.bashrc <<RC
# >>> censor >>>
export CENSOR_ASSETS=$CENSOR_ASSETS CENSOR_DATA_ROOT=$CENSOR_DATA_ROOT CENSOR_OUTPUT_ROOT=$CENSOR_OUTPUT_ROOT
eval "\$($HOME/miniconda3/bin/conda shell.bash hook)" && conda activate censor
# <<< censor <<<
RC
  echo "added; run  source ~/.bashrc  in this shell"
else echo "present"; fi
mkdir -p "$CENSOR_OUTPUT_ROOT"

step "6/6 GPU self-test"
source scripts/setup/env.sh
if [ "$SCHED" = slurm ]; then
  srun ${ACCT:+--account="$ACCT"} --partition="$PART" --qos="$QOS" --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=00:10:00 "$PY" scripts/setup/selftest.py
else
  "$PY" scripts/setup/selftest.py
fi
step "done: $M is ready. Next: the S0 test of the runbook"
