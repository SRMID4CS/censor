#!/usr/bin/env bash
# Bring the SMALL files of finished / failed runs back from a machine, then rebuild results/registry.csv
# (prep_experiments B7). Heavy files (the attack's per-layer PNGs, logs, tensors) stay on the machine.
#
#   bash scripts/exp/sync_back.sh laptop
#   bash scripts/exp/sync_back.sh <machine with ssh> [--exp S0]  # safe while jobs run; repeat as often as you like
# alpha / beta / gamma / cyberserver1 (ssh_host none: only the school laptop reaches them) print the other route:
# scripts/exp/fetch_results.ps1 on the school laptop, then scripts/exp/import_results.py here.
#
# Copies <output_root>/runs/<key>/{DONE,FAILED,RUNNING,job.json,export/**} -> results/runs/<machine>/<key>/ and
# <output_root>/env_lock/*.txt -> results/env_lock/. Uses ssh_host / output_root from configs/machines.yaml
# (ssh_host `local` = a local rsync). --exp limits the copy to that experiment's keys.
set -euo pipefail
cd "$(dirname "$0")/../.."
M=${1:?usage: sync_back.sh <machine> [--exp XID]}; shift
EXP=""; while [ $# -gt 0 ]; do case "$1" in --exp) EXP=$2; shift 2;; *) echo "unknown option $1"; exit 2;; esac; done
PY=${PY:-python}
read -r HOST OUT < <("$PY" -c "
import sys; sys.path.insert(0, 'scripts/exp'); import common
p = common.machine('$M', need=('ssh_host', 'output_root')); print(p['ssh_host'], p['output_root'])")
if [ "$HOST" = none ]; then
  echo "[sync_back] $M has no ssh route from here. On the school laptop (PowerShell):"
  echo "              powershell -ExecutionPolicy Bypass -File fetch_results.ps1 -Machines $M      (scripts/exp/fetch_results.ps1)"
  echo "            (or on $M: python scripts/exp/export_results.py --machine $M, then scp the archive), copy the archives"
  echo "            here, then:  python scripts/exp/import_results.py <archive or folder> [--aggregate XID ...]"; exit 1
fi
[ "$HOST" = local ] || OUT=${OUT#\~/}             # a remote path without ~/ is relative to the remote home
SRC="$OUT/runs/"; [ "$HOST" = local ] || SRC="$HOST:$OUT/runs/"
DEST="results/runs/$M/"; mkdir -p "$DEST" results/env_lock
FILTER=(--include='*/' --include='DONE' --include='FAILED' --include='RUNNING' --include='job.json' --include='export/***' --exclude='*')
if [ -n "$EXP" ]; then
  KEYS=$(mktemp); "$PY" -c "
import sys; sys.path.insert(0, 'scripts/exp'); import common
print('\n'.join(sorted({r['run_key'] + '/' for r in common.read_manifest('$EXP')})))" > "$KEYS"
  FILTER=(--files-from="$KEYS" --ignore-missing-args -r "${FILTER[@]}")      # keys not started yet have no folder
fi
rsync -az --prune-empty-dirs "${FILTER[@]}" "$SRC" "$DEST"
LSRC="$OUT/env_lock/"; [ "$HOST" = local ] || LSRC="$HOST:$OUT/env_lock/"
rsync -az "$LSRC" results/env_lock/ 2>/dev/null || true
echo "[sync_back] $M -> $DEST ($(find "$DEST" -name result.json | wc -l) results)"
"$PY" scripts/exp/collect.py
