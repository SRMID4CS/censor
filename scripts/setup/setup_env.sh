#!/usr/bin/env bash
# Create or update the `censor` conda env for THIS machine's GPU, then run the self-test (prep_experiments B1).
#
#   bash scripts/setup/setup_env.sh                       # auto: sm >= 12.0 -> cu128 nightly, else cu12 (CUDA 12.6)
#   bash scripts/setup/setup_env.sh --spec cu12 --name censor
#   bash scripts/setup/setup_env.sh --selftest-only
#   bash scripts/setup/setup_env.sh --spec cu12 --no-selftest   # bootstrap.sh: the self-test needs the assets first
#   bash scripts/setup/setup_env.sh --torch "torch==2.9.1+cu128 torchvision==0.24.1+cu128" --torch-index https://download.pytorch.org/whl/cu128
#
# Needs: conda (miniconda) on PATH or in ~/miniconda3, internet on the node that runs it (a login node is fine).
# No GPU here (a cluster login node): pass --spec (cu12 for A40 / RTX 4090); the self-test then runs with --no-gpu and
# prints the srun line for the GPU self-test. pip runs with --no-cache-dir (home quotas). Writes env/lock/<host>_pip_freeze.txt. Offline assets: scripts/setup/fetch_assets.sh.
set -euo pipefail
cd "$(dirname "$0")/../.."
NAME=censor; SPEC=auto; SELFTEST_ONLY=0; NO_SELFTEST=0; TORCH=""; TORCH_INDEX=""
while [ $# -gt 0 ]; do case "$1" in
  --name) NAME=$2; shift 2;; --spec) SPEC=$2; shift 2;; --selftest-only) SELFTEST_ONLY=1; shift;;
  --no-selftest) NO_SELFTEST=1; shift;;
  --torch) TORCH=$2; shift 2;; --torch-index) TORCH_INDEX=$2; shift 2;;
  *) echo "unknown option $1"; exit 2;; esac; done

CONDA=$(command -v conda || echo "$HOME/miniconda3/bin/conda")
[ -x "$CONDA" ] || { echo "conda not found (PATH or ~/miniconda3)"; exit 1; }
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 || true)
if [ "$SPEC" = auto ]; then
  [ -n "$CAP" ] || { echo "no GPU visible (nvidia-smi): a login node? pass --spec cu12 (A40 / RTX 4090 / A100 / L4 / T4) or --spec cu128-nightly (sm_120)"; exit 1; }
  if [ "${CAP%%.*}" -ge 12 ]; then SPEC=cu128-nightly; else SPEC=cu12; fi
fi
case "$SPEC" in
  cu12) T_DEF="torch==2.9.1+cu126 torchvision==0.24.1+cu126"; I_DEF=https://download.pytorch.org/whl/cu126;;
  cu128-nightly) T_DEF="torch==2.11.0.dev20260107+cu128 torchvision==0.25.0.dev20260107+cu128"; I_DEF=https://download.pytorch.org/whl/nightly/cu128;;
  *) echo "unknown spec $SPEC"; exit 2;; esac
TORCH=${TORCH:-$T_DEF}; TORCH_INDEX=${TORCH_INDEX:-$I_DEF}
echo "[setup] GPU compute capability ${CAP:-none}; spec $SPEC; env $NAME; torch: $TORCH ($TORCH_INDEX)"

if [ "$SELFTEST_ONLY" = 0 ]; then
  if ! "$CONDA" env list | awk '{print $1}' | grep -qx "$NAME"; then
    # only conda-forge: Anaconda's default channels ask for their terms of service in a non-interactive install
    "$CONDA" create -y -n "$NAME" --override-channels -c conda-forge python=3.10.19 pip=25.3
  fi
fi
PY=$("$CONDA" run -n "$NAME" python -c 'import sys; print(sys.executable)')
if [ "$SELFTEST_ONLY" = 0 ]; then
  # shellcheck disable=SC2086
  "$PY" -m pip install --no-cache-dir --extra-index-url "$TORCH_INDEX" $TORCH
  # torch again on the line: a package that needs another torch must fail here, not replace the pinned build
  # shellcheck disable=SC2086
  "$PY" -m pip install --no-cache-dir --extra-index-url "$TORCH_INDEX" $TORCH -r env/requirements-common.txt
  "$PY" -m pip check || echo "[setup] WARNING: pip check found the conflicts above"
  mkdir -p env/lock
  "$PY" -m pip freeze > "env/lock/$(hostname -s)_pip_freeze.txt"
  echo "[setup] lock written: env/lock/$(hostname -s)_pip_freeze.txt"
fi
echo "[setup] python: $PY"
[ "$NO_SELFTEST" = 0 ] || exit 0
if [ -n "$CAP" ]; then
  "$PY" scripts/setup/selftest.py
else
  "$PY" scripts/setup/selftest.py --no-gpu
  echo "[setup] no GPU here: run the GPU self-test on a compute node, e.g."
  echo "  srun --partition=cybersecurity --qos=low_gpu --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=00:10:00 $PY scripts/setup/selftest.py"
fi
