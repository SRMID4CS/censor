#!/usr/bin/env bash
# Download every model weight the attacks need into ONE folder, then prove it works offline (prep_experiments B2).
#
#   bash scripts/setup/fetch_assets.sh --to /path/to/censor_assets            # on a node WITH internet
#   bash scripts/setup/fetch_assets.sh --to DIR --seed-from-local-cache       # copy what ~/.cache + ./models already hold first
#   bash scripts/setup/fetch_assets.sh --to DIR --verify-only                 # offline check of an existing folder
#
# Contents: hf/ (bert-base-uncased, openai/clip-vit-base-patch32, timm/vit_small_patch16_224.augreg_in21k_ft_in1k,
# evaluate bleu + rouge), torch/ (torchvision VGG-16 + AlexNet for LPIPS), biggan/biggan-deep-256/ (weights + config).
# The ResNet victim is random-init (owner 2026-12-10): no ResNet weights. Then: export CENSOR_ASSETS=DIR; source scripts/setup/env.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
TO=""; SEED=0; VERIFY_ONLY=0; PY=${PY:-python}
while [ $# -gt 0 ]; do case "$1" in
  --to) TO=$2; shift 2;; --seed-from-local-cache) SEED=1; shift;; --verify-only) VERIFY_ONLY=1; shift;;
  --python) PY=$2; shift 2;; *) echo "unknown option $1"; exit 2;; esac; done
[ -n "$TO" ] || { echo "usage: $0 --to DIR [--seed-from-local-cache] [--verify-only]"; exit 2; }
mkdir -p "$TO"/{hf,torch,biggan}
TO=$(cd "$TO" && pwd)

if [ "$SEED" = 1 ] && [ "$VERIFY_ONLY" = 0 ]; then
  echo "[assets] seeding from local caches"
  [ -d "$HOME/.cache/huggingface/hub" ] && mkdir -p "$TO/hf/hub" && for m in models--bert-base-uncased models--openai--clip-vit-base-patch32 models--timm--vit_small_patch16_224.augreg_in21k_ft_in1k; do
    [ -d "$HOME/.cache/huggingface/hub/$m" ] && cp -rn "$HOME/.cache/huggingface/hub/$m" "$TO/hf/hub/" || true; done
  for d in evaluate modules metrics; do [ -d "$HOME/.cache/huggingface/$d" ] && cp -rn "$HOME/.cache/huggingface/$d" "$TO/hf/" || true; done
  [ -d "$HOME/.cache/torch/hub/checkpoints" ] && mkdir -p "$TO/torch/hub/checkpoints" && cp -n "$HOME/.cache/torch/hub/checkpoints/"{vgg16-397923af.pth,alexnet-owt-7be5be79.pth} "$TO/torch/hub/checkpoints/" 2>/dev/null || true
fi

if [ "$VERIFY_ONLY" = 0 ]; then
  echo "[assets] downloading into $TO (online)"
  HF_HOME="$TO/hf" TORCH_HOME="$TO/torch" "$PY" - "$TO" <<'PY'
import json, os, shutil, sys
to = sys.argv[1]
from huggingface_hub import snapshot_download
# repo -> the revision of the laptop's results. Downloaded as `main` (offline loading resolves `main`), then checked.
REV = {"bert-base-uncased": "86b5e0934494bd15c9632b12f734a8a67f723594",
       "openai/clip-vit-base-patch32": "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
       "timm/vit_small_patch16_224.augreg_in21k_ft_in1k": "7e2c55630205e1266030f18370f4c6ed1a514b52"}
for repo, rev in REV.items():
    pat = ["*.json", "*.txt", "*.safetensors", "*.model", "vocab*", "merges*"]
    if "clip" in repo:
        pat.append("pytorch_model.bin")                      # this repo has no safetensors on main
    got = snapshot_download(repo, allow_patterns=pat)
    print("[assets]", repo, got)
    if os.path.basename(got) != rev:
        sys.exit(f"[assets] {repo} is now at {os.path.basename(got)}, the laptop used {rev}: copy the laptop's assets (pack_bundle.sh)")
import evaluate
evaluate.load("bleu"); evaluate.load("rouge")
import lpips
lpips.LPIPS(net="vgg", verbose=False); lpips.LPIPS(net="alex", verbose=False)
# BigGAN: the repo's own loader (pytorch_pretrained_biggan URLs) into a download cache, then the folder form
sys.path.insert(0, ".")
from inversefed.genmodels.imagenet_biggan_io import model as bg
from inversefed.genmodels.imagenet_biggan_io.file_utils import cached_path
dst = os.path.join(to, "biggan", "biggan-deep-256"); os.makedirs(dst, exist_ok=True)
for key, name in ((bg.PRETRAINED_MODEL_ARCHIVE_MAP, bg.WEIGHTS_NAME), (bg.PRETRAINED_CONFIG_ARCHIVE_MAP, bg.CONFIG_NAME)):
    if not os.path.exists(os.path.join(dst, name)):
        src = cached_path(key["biggan-deep-256"], cache_dir="./models/")
        shutil.copyfile(src, os.path.join(dst, name))
print("[assets] biggan", dst, os.listdir(dst))
PY
fi

echo "[assets] verifying OFFLINE from $TO"
GPUFLAG=""; nvidia-smi >/dev/null 2>&1 || GPUFLAG="--no-gpu"      # login node: verify the assets on CPU
CENSOR_ASSETS="$TO" bash -c "source scripts/setup/env.sh && '$PY' scripts/setup/selftest.py $GPUFLAG"
du -sh "$TO" | sed 's/^/[assets] size /'
