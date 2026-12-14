#!/usr/bin/env bash
# How many jobs side by side per GPU? Runs N short copies of the CXGIA bench (bench_speed.py B-GAN, 260 steps, class
# screening off) on EVERY GPU at once, and prints steps per second of the whole machine for each N. Take the N where the
# last column stops growing (by < ~5 %), and set jobs_per_gpu in configs/machines.yaml (or pass --jobs-per-gpu / --parallel).
#
#   bash scripts/bench/pack_curve.sh 2 3 4 5                                   # AWS, or inside a Slurm job
#   srun --partition=cybersecurity --qos=low_gpu --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=01:00:00 \
#        bash scripts/bench/pack_curve.sh 2 3 4 6
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${CENSOR_ASSETS:?source ~/.bashrc first}"
source scripts/setup/env.sh
PY=${PY:-python}; export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
GPUS=${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)}
OUT=$CENSOR_OUTPUT_ROOT/pack_curve/$(date +%Y%m%d-%H%M%S); mkdir -p "$OUT"
for n in "${@:-2}"; do
  pids=()
  for g in ${GPUS//,/ }; do for i in $(seq "$n"); do
    CUDA_VISIBLE_DEVICES=$g "$PY" scripts/bench/bench_speed.py run --bench B-GAN --tag "n$n" --out "$OUT/n$n" \
      -- paths=cluster attack.flat.ys_screen=false > "$OUT/n${n}_gpu${g}_$i.log" 2>&1 &
    pids+=($!)
  done; done
  fail=0; for p in "${pids[@]}"; do wait "$p" || fail=$((fail + 1)); done
  "$PY" - "$OUT/n$n/results.jsonl" "$n" "$fail" <<'PY'
import json, statistics, sys
r = [json.loads(x) for x in open(sys.argv[1])]
v = [x["s_per_step_restart"] for x in r if not x.get("error") and x.get("s_per_step_restart")]
print(f"[pack] {sys.argv[2]} per GPU: {len(v)} ok, {sys.argv[3]} failed | {statistics.mean(v):.3f} s/step per job | "
      f"peak {max(x['peak_reserved_gb'] for x in r):.1f} GB GPU, {max(x['max_rss_gb'] for x in r):.1f} GB RAM per job | "
      f"MACHINE {sum(1 / x for x in v):.2f} steps/s", flush=True)
PY
done
echo "[pack] logs: $OUT"
