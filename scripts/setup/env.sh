# Source this before a run on any machine:   source scripts/setup/env.sh
# Points every model cache at $CENSOR_ASSETS (filled by scripts/setup/fetch_assets.sh) and turns the hubs OFFLINE, so
# a compute node without internet runs exactly what the login node downloaded (prep_experiments B2).
# Set CENSOR_ASSETS (and CENSOR_DATA_ROOT, CENSOR_OUTPUT_ROOT) first, e.g. in ~/.bashrc or the machine profile.
if [ -z "${CENSOR_ASSETS:-}" ]; then
  echo "[env] CENSOR_ASSETS is not set (scripts/setup/fetch_assets.sh --to <dir>)" >&2
  return 1 2>/dev/null || exit 1
fi
export HF_HOME="$CENSOR_ASSETS/hf"
export TORCH_HOME="$CENSOR_ASSETS/torch"
export CENSOR_BIGGAN_DIR="$CENSOR_ASSETS/biggan"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_EVALUATE_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
