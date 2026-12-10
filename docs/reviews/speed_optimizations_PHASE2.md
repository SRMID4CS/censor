# speed_optimizations Phase 2: what landed and what it gains (laptop)

**Date:** 2026-12-11. **Spec:** `docs/speed_optimizations.md`. **Phase 1:** `docs/reviews/speed_optimizations_PHASE1.md`.
**Scope (owner 2026-12-11):** implement my recommendations that work on both the laptop and the servers, measure the
speed-up on the GPU, and list the server-only fixes with estimated gains without implementing or running them. The S4
statistical check is not part of this scope: the changes below give bit-identical metrics on the GPU.
**Status:** not committed (for review).

## 1. What landed

| change | key (DEFAULT_CONFIG / run loop → paper presets) | class | code | tests |
|---|---|---|---|---|
| no cuBLAS workspace pin under determinism | `cublas_workspace_pin`: `true` → `false` | C0 here | `src/pipeline/attack_run.py:_apply_determinism` | TS1 (`tests/pipeline/test_speed_keys.py`) |
| exact CLIP embedding cache | `clip_cache`: `false` → `true` | C0 | `src/attack/clip_cache.py`; `closure.py` (`clip_pair`); `cross_modal.clip_text_embedding_st(z_exact=…)` | TC1–TC3 (`tests/attack/test_clip_cache.py`) |
| GAN text plateau stop (owner decision) | `early_stop_gan_txt_plateau`: `false` → `true` | C2 | config only | TS2 |
| (already committed) lean closure | `fast_closure` → `true` | C0 | 65dd395 | TL1–TL6 |

- **cuBLAS pin.** B33 pinned `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Without it, everything else stays deterministic
  (cuDNN deterministic, deterministic algorithms, math-only attention); PyTorch prints one warning. An explicit
  user-set value is never removed.
- **CLIP cache.**
  - The no-grad CLIP text embedding is cached by (CLIP model, string). Within one step, the image closure and the text
    closure's straight-through term embed the same caption string, and once the caption has converged the string
    repeats every step.
  - The image entry is used only when the new image is `torch.equal` to the last embedded one: on the GAN path, the
    text closure re-embeds the image the image closure just embedded.
  - With the key off, the code path is unchanged.
- **`CODE_VERSION`** is `p2s-2026-12-11` (one bump for the stack, rule S5). All manifests are replanned (S0, R0, X01,
  X05, X05R, X06, X07). `result.json` records the speed keys (`config.speed`), and USAGE.md §4 documents them.
- **Tests:** 554 passed, 16 skipped (545 + TC1–TC3 + TS1–TS2). Golden is unchanged: every key is off or legacy in
  `DEFAULT_CONFIG` and in the golden presets.

## 2. Measured gain (laptop GPU, 1 target, 2 runs per arm, sequential)

Baseline = commit 65dd395 (lean closure on; the three keys forced back to their old values). Stack = the new
`phase2_defaults`. Logs: `captures/prep/speed/p2_stack.log`, `logs2/`.

| bench | baseline s/step | stack s/step | speed-up | metrics baseline vs stack |
|---|---|---|---|---|
| B-GAN (CXGIA, 260 steps) | 0.235 / 0.218 | 0.173 / 0.174 | **1.30×** | identical (LPIPS 0.6953, BLEU 0.658) |
| B-GIFD (260) | 0.154 / 0.145 | 0.127 / 0.125 | **1.18×** | identical (0.6836, 1.0) |
| B-IG (IG+MMGIA, 500) | 0.194 / 0.161 | 0.148 / 0.151 | **1.18×** (1.29× against Phase 1's 0.191–0.198) | identical (0.7711, 0.581) |
| B-PROBE (MSGI, 1000) | 0.106 / 0.111 | 0.100 / 0.076 | **1.07–1.47×** (noisy; ≈ 1.2×) | identical (0.7490, 1.0) |
| CXGIA, 2 600 steps (stack) | — | 0.157 | — | — |

**Since the start of the day (legacy closure, 0.37 s/step CXGIA):** 0.157–0.174 s/step, so **2.1–2.4× per job**. On the
laptop, 2 parallel jobs add another 1.25× in throughput (Phase 1 P1), about 2.7–3× jobs per GPU-hour in total.

**The text plateau stop (P11) did not fire at 2 600 steps** (13 layers × 200 steps): the time and the result were the
same with it on and off. On the GAN path the text's plateau window restarts at every layer, and `early_stop_window`
is 1 000 steps, so the stop can only fire in a layer of at least 1 000 steps (the full budget has 1 000 per layer;
B38 step 4 measured −32 % wall there).
- **Owner, with X01:** if the calibrated budget has shorter layers, the stop does nothing unless the window shrinks
  with it (for example W = steps per layer). That changes the stopping rule (C2).

## 3. Capacity (EXPERIMENTS.md §0.2)

`captures/prep/scripts/pd_dry.py` with 0.165 s/step (the stack, single job), full budget, X18 and the ResNet halves in
the backlog:

| | laptop GPU-h |
|---|---|
| all defs, 1 job at a time | **≈ 3 400** (was ≈ 4 400 after the lean closure, ≈ 7 600 before it) |
| with 2 jobs in parallel (1.25×) | **≈ 2 700** |
| P3 core (X13, X09, X10, X16, X11) | ≈ 2 600 single / ≈ 2 100 packed |

Against ≈ 720 h of one GPU, the **X01 budget cut still has to bring about 4×** (and less if a 24 GB server adds
capacity, §4).

## 4. Server-only fixes (not implemented or run; owner decides)

| id | what | estimated gain | what is needed |
|---|---|---|---|
| P1-S | **3–4 jobs per 24 GB GPU** (L4, 4090, A40) with `OMP_NUM_THREADS=4` per job: `jobs_per_gpu` in `configs/machines.yaml` | **1.3–2× jobs per GPU-hour** | Each job keeps its GPU 17–20 % busy and needs ≤ 3 GB GPU / ≈ 4 GB RAM. One 15-minute packing measurement per machine (`p1_pack.sh`) picks the setting. |
| P2-S | **CUDA MPS** together with P1-S | +10–30 % on top of P1-S | The laptop's flat packing curve (time-slicing) is what MPS removes. Start / stop the daemon in the AWS and Slurm launch scripts; RMIT / CYBERSERVER1 must allow the daemon. |
| P14-S | `deterministic: false` | ≈ 1.1× on top of this stack | Runs stop being repeatable (B33), and cuDNN benchmark needs ≈ 10 GB GPU per job, which blocks P1-S. **Not recommended.** |

## 5. Not done, with reasons (from Phase 1)
- **No measurable gain:** TF32, fused Adam, thread limits on a single job.
- **Slower or wrong:** bf16 priors (BigGAN latent-gradient cosine 0.75), channels_last (crash), `torch.compile` of CLIP
  or BigGAN (compile time not repaid; recompiles at every stage switch). The victim's double backward cannot be
  compiled at all.
- **Too small for the work:** syncs (≈ 2 %), trace / eval (1–3 %), persistent worker (probes only, ≈ 1 h saved in
  total).
- **C2, needs data:** restart pruning (needs X01's 4-restart traces). CLIP every k steps changes CXGIA and was not
  pursued.
