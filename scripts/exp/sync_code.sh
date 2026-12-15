#!/usr/bin/env bash
# Put a machine's checkout on an exact commit (prep_experiments B7). The commit must already be on the remote the
# machine fetches from (push it yourself first; this script never pushes). Runs refuse a dirty tree on the machine.
#
#   bash scripts/exp/sync_code.sh cyberserver1            # this checkout's HEAD
#   bash scripts/exp/sync_code.sh cyberserver1 <commit|tag>
set -euo pipefail
cd "$(dirname "$0")/../.."
M=${1:?usage: sync_code.sh <machine> [commit]}; REF=${2:-$(git rev-parse HEAD)}
PY=${PY:-python}
read -r HOST REPO < <("$PY" -c "
import sys; sys.path.insert(0, 'scripts/exp'); import common
p = common.machine('$M', need=('ssh_host', 'repo')); print(p['ssh_host'], p['repo'])")
[ "$HOST" = none ] && { echo "[sync_code] $M has no ssh route from here: on $M run  cd $REPO && git pull  (after pushing)"; exit 1; }
git branch -r --contains "$REF" | grep -q . || { echo "[sync_code] $REF is on no remote branch: push it first"; exit 1; }
CMD="cd $REPO && git fetch --all --tags --quiet && test -z \"\$(git status --porcelain --untracked-files=no)\" && git checkout --quiet $REF && git log -1 --oneline"
if [ "$HOST" = local ]; then bash -c "$CMD"; else ssh "$HOST" "$CMD"; fi
