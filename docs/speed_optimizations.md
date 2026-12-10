# Feature: speed_optimizations

**Type:** Performance work in two phases. Phase 1 measures and reports with no tracked code changes. Phase 2 implements whatever the owner approves. Each phase ends with a report and an owner go/no-go.
**Owner:** Lakith. **Written:** 2026-12-11. **Time box:** Phase 1 ≤ 1 day, Phase 2 ≤ 2 days. The TDSC deadline is 9 Jan 2027, so speed work must not eat the experiment window.
**Builds on:** `docs/reviews/batched_restarts_FEASIBILITY.md` (2026-12-11):
- GPU busy about 17 % of wall time; kernels of 1–15 µs; the job is bound by Python and kernel launches.
- Prototype overhead cuts gave 1.5–1.6×.
- The attack is chaotic: a 1e-7 perturbation changes a target's final LPIPS by about 0.04.

The lean closure (`fast_closure`, L1–L6) is already approved and counts as the **baseline** for this work. Batched restarts stay in the backlog.

**Goal:** find every change that gives a **significant** gain (≥ 1.15× on its own, or a clear gain when stacked) in **jobs per GPU-hour** on our machines, and implement the practical ones.

---

## 0. Rules (do not re-open; flag only if something blocks)

| # | Rule |
|---|---|
| S1 | **The metric is throughput:** jobs per GPU-hour at each machine's real packing (jobs per GPU), not the seconds per step of a single job. Report both. |
| S2 | **Every candidate gets one class.** **C0** = same math in a different order: checked by per-call equality in float64, atol 1e-10. **C1** = numerics change (TF32, bf16, compile): checked by a per-call tolerance plus the statistical check (S4). **C2** = changes the method or the budget (what runs, or how long): needs an owner decision, the statistical check, and possibly a sentence in the paper. |
| S3 | **No step-wise equivalence tests** across a change. The attack is chaotic, so traces diverge after about 3 steps whatever you do. Results are checked per call and statistically only. |
| S4 | **Statistical check, run once in Phase 2** for the final stack: 10 proxy ids × {GIFD, CXGIA} × COCO, d6, at the calibrated (or a short fixed) budget, stack on vs off, same GPU. Report the paired LPIPS-VGG difference, a Wilcoxon test, and **run-to-run spread** measured with two "off" runs of the same targets. Pass: the difference is inside the run-to-run spread. |
| S5 | **Each change sits behind its own config key.** It is off in `DEFAULT_CONFIG` (golden unchanged) and on in `configs/attack/phase2_defaults.yaml` only after approval. **One** `CODE_VERSION` bump covers the whole approved stack, so run keys change once and S0 re-runs once. |
| S6 | **Do not edit** the FedCola model files, `defense.py`, or anything D4 marks untouched. Use wrappers and adapters. |
| S7 | **Skip** any candidate under 1.10× on its own that is not cheap (> 0.5 day of work), and any candidate that needs a second copy of model code. |

---

## Phase 1: Examine (benchmark only, no tracked code changes)

### 1.1 Benchmark harness
`scripts/bench/bench_speed.py` (tracked; it is tooling, not attack code). Fixed bench set, COCO, d6, 1 target, `fast_closure: true`:

| bench | attack | budget |
|---|---|---|
| B-GAN | CXGIA | 260 joint steps + 1 stage switch |
| B-GIFD | GIFD | same |
| B-IG | IG + MMGIA | 500 steps |
| B-PROBE | MSGI probe (X05) | full probe length |
| B-JOB | CXGIA | full job from process start to `result.json` (includes startup and eval) |

For each bench, report:
- s/step;
- startup time (imports, model and weight loading, true-gradient computation);
- eval and trace time;
- peak memory;
- GPU busy % (`torch.profiler` or `nvidia-smi dmon`);
- CPU % of the process.

Machines: the **laptop** always, plus **one 24 GB GPU** if available (AWS L4 preferred; otherwise an RMIT 4090 or A40). Write everything to `captures/prep/speed/` and a summary CSV.

### 1.2 Candidates to measure

Measure each candidate on its own against the baseline, then stack the winners. "Expected" is a guess for prioritising; Phase 1 replaces it with a measurement.

| id | candidate | class | where | expected | notes / checks |
|---|---|---|---|---|---|
| **P1** | **Job packing:** 1/2/3/4 jobs per GPU; set `OMP_NUM_THREADS` / `torch.set_num_threads` per job so jobs don't fight over the CPU | — (no code) | runners, machine profiles | **high** on 24 GB GPUs | The GPU is idle more than 80 % of the time, so concurrent jobs should scale until the CPU or GPU saturates. Find the knee per machine. |
| **P2** | **CUDA MPS** (Multi-Process Service) on Linux GPUs, together with P1 | — | AWS / RMIT launch scripts | medium | Concurrent kernels from several processes instead of time-slicing. Check whether it works under WSL; if not, laptop = N/A. On RMIT, check whether users are allowed to start the MPS daemon. |
| **P3** | **TF32** for matmul and cuDNN (`allow_tf32`, `set_float32_matmul_precision('high')`) | C1 | run entry point | low–medium | Ampere and Ada only. Check the current setting first. Note: gradient matching is a cosine over many elements, so check per-call error on `sim_cmpr0`. |
| **P4** | **bf16 autocast for the frozen priors only** (BigGAN forward and backward to the latent; CLIP image and text encode); victim and gradient matching stay fp32 | C1 | generator and CLIP wrappers | medium on the GAN path | BigGAN is GPU-bound and becomes the biggest cost once the overhead is cut. Report per-call error and whether the CLIP and TV terms change meaningfully. |
| **P5** | **`channels_last`** for BigGAN (together with P4) | C0/C1 | generator wrapper | low–medium | Only worth it if P4 shows tensor-core use. |
| **P6** | **`torch.compile` / CUDA graphs on forward-only frozen parts:** CLIP image encoder, BigGAN `G>s` for the active stage | C1 | wrappers | unknown | Targets launch overhead directly. Watch for graph breaks, recompiles at each ILO stage switch, and compile time per job (it must be paid back within one job). Do **not** try to compile the victim double backward in Phase 1; just record whether `create_graph` blocks it. |
| **P7** | **Fused / foreach Adam** (`fused=True` or `foreach=True`) and `zero_grad(set_to_none=True)` | C0 | optimiser construction | low | Cheap. Check that `SphericalOptimizer` wraps it correctly. |
| **P8** | **Persistent worker:** one process runs many manifest jobs back to back and keeps BigGAN, CLIP, LPIPS and the victim loaded; it resets RNG and state per job | C0 | `run_local.py` / Slurm array task | high for short jobs (X05/X06/X07 probes, S0) | Measure startup share (B-JOB, B-PROBE). Job isolation risk: per-job state must be reset (seed, victim weights, caches from L1–L2). Add a test that the same job run fresh or as the 3rd job in a worker gives identical `result.json` metrics on CPU. |
| **P9** | **Eval and trace cost:** LPIPS/SSIM at `trace_eval_every: 250` under `inference_mode`; batch the eval of all restarts; trace write buffering | C0 | trace hook | low | Only worth doing if B-JOB shows more than 5 % in eval or trace. |
| **P10** | **Remaining per-step syncs** (`.item()`, `.cpu()`, Python `float()` on tensors) after L5, especially early stop | C0 | closure, joint loop | low–medium | Use the profiler's sync events. Option: check early stop every k steps instead of every step. **That is C2** because it changes when a restart stops; report it separately. |
| **P11** | **Text-side freeze:** stop the text closure once the text gradient-match loss has plateaued (no ground truth used) | C2 | joint loop | **up to ~40 %** on joint attacks | There are 2 closures per joint step (image + text). Text converges in about 200–400 iterations (paper Table VII). Measure the closure split and when the text plateau happens. The method changes: the image side's CLIP text anchor freezes. Owner decision. |
| **P12** | **Restart pruning** (successive halving): run all R restarts for a short warm-up, then drop the worst by gradient-match score (never by a ground-truth metric) | C2 | restart loop | up to ~2× | This is a budget change, so it overlaps with X01. Implement it only if X01's restart analysis supports it; Phase 1 only estimates the saving from the existing traces (X01 / S0 `trace.jsonl`: how often the final best restart is already best at step t). |
| **P13** | **CLIP term every k steps** (reuse the last value) | C2 | CLIP term | medium | Probably reject: it changes CXGIA itself. Measure only if CLIP is still more than 20 % of a step after P4/P6. |

Not in scope: smaller images (changes the threat model and breaks comparability with the paper); batched restarts (backlog); multi-target batching (breaks the one-job-per-(cell, target, seed) manifest model).

### 1.3 Phase 1 report (`docs/reviews/speed_optimizations_PHASE1.md`)
1. Baseline profile per bench (lean closure on), with the share of each component. Say what the bottleneck is now: GPU, Python, startup or eval.
2. **One row per candidate:**
   - measured speed-up on its own (laptop / 24 GB GPU);
   - class;
   - effort (hours);
   - risk;
   - per-call error (for C0/C1);
   - recommendation: **do / skip / owner decision**.
3. **Stacked result** for the recommended C0+C1 set: jobs per GPU-hour on each machine, with the best jobs-per-GPU setting.
4. **Updated capacity:** re-run `pd_dry.py` with the stacked throughput (full and calibrated budgets), for laptop + g6.12xlarge.
5. A separate list of the C2 candidates with estimated savings and the effect on the method or the paper.

**Ask the owner** at the end of Phase 1: which candidates go into Phase 2, any C2 decisions, and the jobs-per-GPU settings per machine.

---

## Phase 2: Implement the approved set

### 2.1 Order (cheapest and safest first; skip whatever was not approved)
1. Config and runner changes: P1 jobs per GPU in `configs/paths/<machine>.yaml`, thread limits, P2 MPS start/stop in the AWS and RMIT launch scripts.
2. C0 code: P7, P9, P10 (without the C2 option), P8 persistent worker.
3. C1 code: P3, then P4 (+ P5), then P6.
4. C2 items only if the owner approved them, each behind its own key with its own statistical check.

### 2.2 Per-change requirements
- Its own key, off in `DEFAULT_CONFIG`, documented in `USAGE.md`, recorded in `result.json`.
- **C0:** per-call equality test on CPU, float64, atol 1e-10 against the current function.
- **C1:** per-call tolerance test on GPU, with the measured max relative error written into the test docstring.
- **P8:** job-isolation test (fresh vs third job in the worker: identical metrics on CPU with determinism forced). A worker must exit after N jobs or on any exception, and the runner's `RUNNING` / `DONE` / `FAILED` claiming must keep working.
- **P6:** compile time logged; a fallback to eager mode on compile failure, logged loudly (the fallback does not change results).
- Existing suite passes (502 + new). Golden unchanged (all keys off).

### 2.3 Close-out
1. Turn the approved keys on in `phase2_defaults.yaml`; **one** `CODE_VERSION` bump.
2. Run the S4 statistical check on the full stack (≈ 2–3 GPU-h).
3. Re-run the Phase 1 benches with the stack on; report final throughput per machine.
4. Update `EXPERIMENTS.md` §0.2 (capacity) and the machine profiles; re-run S0.
5. Write `docs/reviews/speed_optimizations_PHASE2.md`: what landed, the measured gain per machine, the S4 result, and anything deferred.

**Phase 2 done when:** the suite passes, golden is unchanged, S4 passes, and the new capacity numbers are in `EXPERIMENTS.md`.
