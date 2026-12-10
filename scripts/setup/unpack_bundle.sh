#!/usr/bin/env bash
# Unpack a pack_bundle.sh tarball into DEST and verify both halves offline (prep_experiments B2).
#   bash scripts/setup/unpack_bundle.sh BUNDLE.tar DEST
# Prints the two export lines to put in the machine's shell profile.
set -euo pipefail
cd "$(dirname "$0")/../.."
B=${1:?usage: unpack_bundle.sh BUNDLE.tar DEST}; DEST=${2:?}
mkdir -p "$DEST"; tar -xf "$B" -C "$DEST"; DEST=$(cd "$DEST" && pwd)
A=$(tar -tf "$B" | head -1 | cut -d/ -f1); D=$(tar -tf "$B" | grep -v "^$A/" | head -1 | cut -d/ -f1)
bash scripts/setup/fetch_data.sh --root "$DEST/$D" --verify-only
bash scripts/setup/fetch_assets.sh --to "$DEST/$A" --verify-only
echo "export CENSOR_ASSETS=$DEST/$A"
echo "export CENSOR_DATA_ROOT=$DEST/$D/"
