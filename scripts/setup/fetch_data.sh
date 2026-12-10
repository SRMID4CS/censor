#!/usr/bin/env bash
# Data for every planned experiment under ONE root ($CENSOR_DATA_ROOT, = FedCola --data_path and, since B49, the
# torchvision CIFAR root), then a checksum list so any machine can prove it holds the same files (prep_experiments B2).
#
#   bash scripts/setup/fetch_data.sh --root $CENSOR_DATA_ROOT                 # COCO + Flickr30k subset + CIFAR-100 (online)
#   bash scripts/setup/fetch_data.sh --root DIR --cifar-from N/A              # copy an existing cifar-100-python instead
#   bash scripts/setup/fetch_data.sh --root DIR --verify-only                 # offline: counts + sha256 vs DIR/data_checksums.sha256
#   bash scripts/setup/fetch_data.sh --root DIR --verify-only --against FILE  # ... vs another machine's checksum file
#
# COCO / Flickr30k: scripts/fetch_data_subset.py (exact FedCola test split; only the images the attacked index range
# needs). --num-images 256 (default here) covers test indices 0..1279: N_EVAL = 20 (ids 10..200), proxy MSGI ids, and
# the ~100-target backlog (ids 10..1000). CIFAR-100: torchvision (its own md5 check).
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=${CENSOR_DATA_ROOT:-}; N=256; CIFAR_FROM=""; VERIFY_ONLY=0; AGAINST=""; PY=${PY:-python}
while [ $# -gt 0 ]; do case "$1" in
  --root) ROOT=$2; shift 2;; --num-images) N=$2; shift 2;; --cifar-from) CIFAR_FROM=$2; shift 2;;
  --verify-only) VERIFY_ONLY=1; shift;; --against) AGAINST=$2; shift 2;; --python) PY=$2; shift 2;;
  *) echo "unknown option $1"; exit 2;; esac; done
[ -n "$ROOT" ] || { echo "set --root or CENSOR_DATA_ROOT"; exit 2; }
mkdir -p "$ROOT"; ROOT=$(cd "$ROOT" && pwd)

if [ "$VERIFY_ONLY" = 0 ]; then
  "$PY" scripts/fetch_data_subset.py --root "$ROOT" --num-images "$N"
  if [ -n "$CIFAR_FROM" ]; then
    [ -d "$ROOT/cifar-100-python" ] || cp -r "$CIFAR_FROM/cifar-100-python" "$ROOT/"
    [ -f "$ROOT/cifar-100-python.tar.gz" ] || [ ! -f "$CIFAR_FROM/cifar-100-python.tar.gz" ] || cp "$CIFAR_FROM/cifar-100-python.tar.gz" "$ROOT/"
  fi
  "$PY" -c "import sys, torchvision; [torchvision.datasets.CIFAR100(root=sys.argv[1], train=t, download=True) for t in (True, False)]" "$ROOT"
  ( cd "$ROOT" && find coco flickr30k_images cifar-100-python -type f ! -name "*~" | LC_ALL=C sort | xargs sha256sum ) > "$ROOT/data_checksums.sha256"
  for f in coco_subset.json flickr30k_subset.json train.csv test.csv; do ( cd "$ROOT" && sha256sum "$f" ) >> "$ROOT/data_checksums.sha256"; done
  echo "[data] wrote $ROOT/data_checksums.sha256 ($(wc -l < "$ROOT/data_checksums.sha256") files)"
fi

echo "[data] verifying $ROOT"
( cd "$ROOT" && sha256sum --quiet -c "${AGAINST:-data_checksums.sha256}" ) && echo "[data] checksums OK"
"$PY" - "$ROOT" <<'PY'
import json, os, sys
root = sys.argv[1]
for name, d in (("coco", "coco/all_images"), ("flickr30k", "flickr30k_images")):
    m = json.load(open(os.path.join(root, f"{name}_subset.json")))
    have = len(os.listdir(os.path.join(root, d)))
    print(f"[data] {name}: {m['num_distinct_images']} distinct images expected, {have} on disk, test indices 0..{m['num_indices'] - 1}")
    assert have >= m["num_distinct_images"], name
print("[data] cifar-100-python:", sorted(os.listdir(os.path.join(root, "cifar-100-python"))))
PY
du -sh "$ROOT" | sed 's/^/[data] size /'
