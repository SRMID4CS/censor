#!/usr/bin/env bash
# One tarball of $CENSOR_ASSETS + $CENSOR_DATA_ROOT for machines with small quotas or no internet (prep_experiments B2).
#   bash scripts/setup/pack_bundle.sh OUT.tar        (needs CENSOR_ASSETS and CENSOR_DATA_ROOT set)
# Then copy OUT.tar to the machine and run scripts/setup/unpack_bundle.sh there.
set -euo pipefail
OUT=${1:?usage: pack_bundle.sh OUT.tar}
: "${CENSOR_ASSETS:?}" "${CENSOR_DATA_ROOT:?}"
tar -cf "$OUT" -C "$(dirname "$CENSOR_ASSETS")" "$(basename "$CENSOR_ASSETS")" -C "$(cd "$CENSOR_DATA_ROOT" && cd .. && pwd)" "$(basename "$(cd "$CENSOR_DATA_ROOT" && pwd)")"
echo "[bundle] $OUT: $(du -h "$OUT" | cut -f1) — assets $(basename "$CENSOR_ASSETS")/ + data $(basename "$(cd "$CENSOR_DATA_ROOT" && pwd)")/"
