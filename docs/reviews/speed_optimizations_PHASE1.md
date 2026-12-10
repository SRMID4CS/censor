# speed_optimizations Phase 1: measurements (laptop)

**Date:** 2026-12-11. **Spec:** `docs/speed_optimizations.md`. **Baseline:** commit 65dd395 (lean closure on).
**Machine:** laptop only, RTX 5070 Ti Laptop (sm_120, 12 GB), WSL, 24 logical CPUs, 15 GB RAM. No 24 GB GPU was
reachable (AWS / CYBERSERVER1 access pending), so every server number below is an estimate.
**Harness:** `scripts/bench/bench_speed.py` (tracked tooling). It runs the real `run_attack.py` in-process; candidates
are applied by monkeypatching. Raw data: `captures/prep/speed/` (`results.jsonl`, `p1_*.log`, `logs/`).
Laptop timings vary by about ±5 % run to run, with an occasional ±20 % outlier, so every decision uses at least two
runs.

## 1. Baseline (lean closure on): the job is bound by Python and kernel launches

| bench | s/step (per restart) | startup | after the attack | peak GPU | CPU (one process) |
|---|---|---|---|---|---|
| B-GAN (CXGIA, 260 steps) | 0.227 / 0.230 | 7.2 s | 4.2 s | 2.49 GB | 103 % |
| B-GIFD (260) | 0.155 | 7.5 s | 4.2 s | 2.27 GB | 109 % |
| B-IG (IG+MMGIA, 500) | 0.198 / 0.191 | 7.2 s | 1.7 s | 1.66 GB | 103 % |
| B-PROBE (MSGI, 1000) | 0.103 | 6.3 s | 1.8 s | 1.41 GB | 112 % |
| B-JOB (CXGIA, 4 restarts) | 0.216 | 7.2 s | 4.2 s | 2.90 GB (RSS 3.9 GB) | 101 % |

- **GPU busy 17–20 %** (`torch.profiler`, 40 closures): B-GAN 20 %, B-IG 17 %, B-PROBE 18 %.
  - Kernel launches per closure: 6 200 (B-GAN), 5 200 (B-IG), 3 400 (B-PROBE).
  - One CPU core is saturated, so the bottleneck is Python plus kernel launches.
- **Syncs:** about 60 `.item()` calls per closure, but they cost only about 2 % of wall time. The GPU drains its queue
  faster than the CPU fills it, so a sync waits for almost nothing.
- **Startup and post-processing:** 0.1 % of a full CXGIA job (13 000 × 4 restarts ≈ 3.1 h); 7 % of a probe.

**B-GAN attribution** (synchronised timers; overlapping time is counted inside each item):

| item | share |
|---|---|
| backward (victim double backward + CLIP + BigGAN) | 35 % |
| CLIP straight-through text term | 12 % |
| victim gradient + matching terms | 11 % |
| CLIP image | 7.6 % |
| BigGAN forward | 7.4 % |
| victim forward | 7 % |
| CLIP text (no grad) | 3.8 % |
| trace evaluation | 1.3 % |
| patch prior | 1 % |
| decode | 0.9 % |
| everything else | < 1 % |

The text closure costs as much as the image closure (24.8 s vs 23.4 s).

## 2. Candidates, each on its own

Per-call errors (`percall.json`):
- P3 TF32: cost relative error 2e-5; image-gradient cosine 0.9999994.
- P4 bf16 BigGAN: **latent-gradient cosine 0.75**; image max abs error 1.99.
- P4 bf16 CLIP: embedding cosine 0.99997; image-gradient cosine 0.9994.
- P5 channels_last BigGAN, fp32: image max abs error 1.06; latent-gradient cosine 0.97.

| id | candidate | class | B-GAN s/step (baseline 0.227–0.232) | B-IG s/step (baseline 0.191–0.198) | effort | recommendation |
|---|---|---|---|---|---|---|
| P1 | packing on the laptop: 2 / 3 / 4 jobs (4 threads each) | — | 1.25× / 1.29× / 1.26× throughput vs 1 job | 1.05× / 1.05× at 2 / 3 jobs | — | keep `--parallel 2` (already set); the GPU time-slices between processes (no MPS) |
| P1 | thread limits (`set_num_threads` 1–8, `OMP_NUM_THREADS`) | — | ±5 % (noise), identical results | ±5 % | — | skip (+3–7 % only when packed) |
| P2 | CUDA MPS | — | N/A (no MPS under WSL) | N/A | — | server-only (§4) |
| P3 | TF32 matmul (cuDNN TF32 already on) | C1 | 0.222 (1.03×) | 0.186 (1.04×) | — | skip (within noise) |
| P4 | bf16 autocast for BigGAN + CLIP | C1 | 0.267 (slower) | 0.218 (slower) | — | reject: slower, and the BigGAN gradient is wrong (cosine 0.75) |
| P5 | channels_last BigGAN (+bf16) | C0/C1 | crash (`view` on a non-contiguous tensor) | — | — | reject |
| P6 | `torch.compile` CLIP vision | C1 | 0.288 (slower; compile not repaid in 260 steps) | 0.184 (1.05×) | — | skip |
| P6 | `torch.compile` BigGAN | C1 | 0.603 (recompiles at every stage switch) | — | — | reject. The victim double backward is not compilable at all (`create_graph`) |
| P7 | fused Adam | C0 | 0.229 (1.0×) | 0.189 (1.0×) | — | skip (each optimiser holds one tensor) |
| P8 | persistent worker | C0 | startup 0.1 % of a full job | probes 7 % | > 1 day | skip (only probes gain; X05–X07 ≈ 15 GPU-h → saves ≈ 1 h) |
| P9 | eval / trace cost | C0 | 1–3 % | 1 % | — | skip (< 5 %) |
| P10 | remaining syncs | C0 | ≈ 2 % | ≈ 2 % | — | skip |
| P11 | text plateau stop on the GAN path (`early_stop_gan_txt_plateau`) | C2 | no effect at 260 steps (plateau window W = 1 000) | — | config only | **owner 2026-12-11: ON.** B38 step 4: CXGIA −32 % wall at the full budget, image −0.5 dB PSNR (1 target) |
| P12 | restart pruning | C2 | no data (every existing run has 1 restart) | — | — | estimate from X01's 4-restart traces |
| P13 | CLIP every k steps | C2 | CLIP ≈ 23 % of B-GAN | — | — | probably reject (changes CXGIA); the exact cache below takes part of it for free |
| **P14** | **`deterministic: false`** (B33 off) | C1 | **0.182–0.186 (1.25×)** | **0.146 (1.33×)** | — | not recommended as a whole: runs are no longer repeatable, and peak memory 2.5 → 9.6 GB (cuDNN benchmark) breaks laptop packing. Split below |
| P14a | only flash / mem-efficient attention back on | C1 | 0.225 (1.0×; repeatable, different kernel) | — | — | skip |
| P14b | only `cudnn.benchmark` | C1 | 0.242–0.256 (slower; re-benchmarks at each stage; **9.6 GB**; not repeatable) | — | — | reject |
| P14c | only `use_deterministic_algorithms(False)` | C1 | 0.219–0.225 (1.03×; not repeatable) | — | — | skip |
| **P14d** | **only no `CUBLAS_WORKSPACE_CONFIG` pin** (everything else deterministic) | C0 here | **0.194–0.203 (1.15×)** | **0.162–0.166 (1.19×)** | 1 h | **do.** Every metric line bit-identical to the pinned reference, still repeatable, peak memory slightly lower |
| new | **`clip_cache`**: exact reuse of the caption's CLIP text embedding (the same string, twice per step; repeats once the caption has converged) and of the GAN image's CLIP embedding in the text closure | C0 | estimate 5–10 % on CLIP methods | — | 2 h | **do** |

## 3. Recommended set (implemented in Phase 2; works on the laptop and the servers)
P14d (`cublas_workspace_pin: false`), `clip_cache`, P11 (owner decision), and laptop packing unchanged (2 jobs).
Measured result: `docs/reviews/speed_optimizations_PHASE2.md`.

## 4. Server-only candidates (not implemented or run; owner decides after Phase 2)

| id | what | estimated gain | basis |
|---|---|---|---|
| P1-S | **pack 3–4 jobs per 24 GB GPU** (L4, 4090, A40), plus `OMP_NUM_THREADS=4` per job | **1.3–2× jobs per GPU-hour** | Each job keeps the GPU 17–20 % busy, needs ≤ 3 GB GPU and ≈ 4 GB RAM; the laptop saturates at 2 jobs (1.25×), a desktop or server GPU with more SMs and a stronger CPU should go further. Needs one measurement per machine (1/2/3/4 jobs × B-GAN, ≈ 15 min). |
| P2-S | **CUDA MPS** with P1-S | +10–30 % on top of P1-S | Kernels from different processes run concurrently instead of time-slicing; the laptop's poor packing scaling is the time-slicing signature. Needs the MPS daemon (AWS: yes; RMIT / CYBERSERVER1: check permission). |
| P14-S | `deterministic: false` on servers with RAM / GPU headroom | ≈ 1.25–1.33× per job on top of the stack (laptop measurement; overlaps with P14d, so the extra part is ≈ 1.1×) | Owner decision (B33 repeatability). Needs ≈ 10 GB GPU per job (cuDNN benchmark), which kills packing on 24 GB. Not recommended. |
