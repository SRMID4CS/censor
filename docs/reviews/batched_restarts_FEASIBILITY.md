# batched_restarts: feasibility check

**Outcome (owner 2026-12-11):** the lean closure (§5) was implemented without the optional statistical check, and
batched restarts went to the backlog.
- Code: `src/attack/fast_match.py`, `ClosureMixin._fast_plan` / `_fast_match`; key `fast_closure` (DEFAULT_CONFIG
  false, `configs/attack/phase2_defaults.yaml` true). L5 (`.item()` syncs) was not done: the stop rule reads C_m every
  step anyway.
- Tests: TL1–TL6 in `tests/attack/test_fast_closure.py`; 545 pass.
- Measured on the real code (`captures/prep/batched/fast/summary.txt`, laptop, 1 restart):

| run | off | on | speed-up |
|---|---|---|---|
| CXGIA, 520 steps | 192.5 s | 111.1 s | 1.73× |
| IG, 100 / 100 steps | 22.8 s | 10.1 s | 2.27× |
| GIFD+MMGIA, 130 steps | 51.7 s | 33.8 s | 1.53× |
| msgi, 100 / 100 steps | 18.3 s | 10.4 s | 1.75× |

- Run keys change through the resolved config (`fast_closure: true`), so `CODE_VERSION` stays as it is
  (`src/version.py` policy).
- The first real run silently took the legacy body: the configs write `defense_method: 'None'` as a string. This is
  fixed (the same "no defence" spellings as the validator) and tested (TL4).

The report as written before the decision follows.

**Date:** 2026-12-11. **Scope:** `docs/batched_restarts.md`. Is the feature practical and feasible, and does it
improve speed? Measured on the laptop (RTX 5070 Ti, 12 GB), d6, COCO, CXGIA, commit 6e6f50e.
Scripts and logs are in `captures/prep/batched/` (local, untracked).

## Verdict
- **Batched restarts as specified: not recommended now.** Four blockers (§2): the victim cannot run under
  `torch.func` without a re-implemented forward; BigGAN gains only 1.46× from batching; batch-4 memory halves the
  laptop's job slots; and the specified equivalence tests cannot pass, because the attack is chaotic (§3).
- **The speed is lost to per-step overhead, not GPU arithmetic.** The GPU is busy for **17 %** of wall time.
  Removing three overheads (a prototype, no tracked code changed) already gives **1.5–1.6× end to end** (§4).
- **Recommendation: a "lean closure" change first** (§5). It is small and local, keeps 2 jobs per GPU, helps every
  attack (IG and the MSGI probes too), and needs no golden rerun if it sits behind an off-by-default key. Batched
  restarts go to the backlog, to be re-profiled after the lean closure lands.

## 1. Where the time goes (baseline)

cProfile, 260 joint steps (520 closures; `prof_cxgia.sh`): ≈ 0.17 s per closure.

| item | time | share of closure time |
|---|---|---|
| backward / double backward | 33.5 s | 38 % |
| `compute_confidence`: 4 calls per closure, a Python loop over every parameter (180 k `torch.dot` calls) | 18.6 s | 21 % |
| CLIP terms (image + straight-through text) | 14.6 s | 16 % |
| `reconstruction_costs`: per-parameter loop; `sim_cmpr0` runs a full `topk` on every FIXED true-gradient tensor, every step, for a mask that is all ones at ratio 0 | 12.2 s | 14 % |
| victim forward | 5.4 s | 6 % |

`torch.profiler` over 40 closures (`gpu_busy.py`):
- GPU kernel time is 1.57 s of 9.5 s wall, about 17 %. Kernels average 1–15 µs.
- The job is bound by kernel launches and Python, and the GPU sits idle more than 80 % of the time.
- Other per-step waste:
  - `torch.cuda.empty_cache()` in every closure (`src/attack/closure.py:290`);
  - gradients for all 155 parameters, with the unused ones zero-filled (including the 30 522 × 384 BERT
    embedding);
  - several `.item()` syncs per closure.

## 2. Batched restarts: what blocks it

Component benchmark (`bench.py`, 4 restarts):

| component | 4 × batch 1 | batch 4 | speed-up |
|---|---|---|---|
| victim closure core: `autograd.grad` + cost + confidence + backward | 333 ms | `vmap` fails (below) | — |
| BigGAN-deep-256 fwd + bwd | 118 ms | 81 ms | 1.46× |
| CLIP image fwd + bwd | 34 ms | 12 ms | 2.86× |

1. **The victim cannot run under `torch.func`.** `FedCola/src/models/mome.py:817` does
   `self.pos_embed = self.pos_embed.to(x.device)` inside `forward`, so `functional_call` fails for any substituted
   parameter dict (`tie_weights` True or False). E6 forbids editing the model. `pos_embed` cannot be left out of
   the batched gradient: `pos_embed` and `cls_token` carry 97 % of d6's image-gradient norm
   (`docs/reviews/prep_R0_REPORT.md`). The only route is an adapter that re-implements that forward, a second copy
   of the model code to keep in sync.
2. **The generator barely gains.** BigGAN-deep is already GPU-bound at batch 1 (≈ 30 ms per restart) and gives
   only 1.46×. Once the victim overhead is cut (§4), BigGAN becomes the largest single cost on the GAN path.
3. **Memory.** Peak memory reached 9.9 GB with BigGAN at batch 4 (victim and CLIP loaded). On the 12 GB laptop,
   `restart_batch: 4` means 1 job per GPU instead of today's 2, which gives back most of the gain.
4. **Size and risk.** The GAN path runs restarts outermost and steps inside each layer (`src/attack/joint.py:218`).
   Per-restart state includes:
   - early-stop `break`s (B38: a restart can leave a layer mid-way; default `early_stop: stop`);
   - zero-step layers (B39);
   - text tail loops;
   - `SphericalOptimizer` and the ILO projection;
   - the warm-up latches and the trace.

   Batching needs masked updates for frozen restarts, including their Adam state, in the most complex loop of the
   repo.

## 3. The attack is chaotic, so step-wise equivalence cannot be tested

The prototype in §4 changes only the float summation order: single calls agree to ≈ 2e-7. Per-step trace,
base vs prototype (`lean_trace/`):

| step | relative difference of the match loss |
|---|---|
| 0–1 | 1e-7 |
| 2 | 1.4e-4 |
| 3 | 1.4e-2 |
| later | 2e-3 to 1.6e-1 (different but similar trajectories) |

Adam's first steps are close to `lr·sign(g)`, so float noise on near-zero gradient elements flips whole steps.
Each arm is bit-reproducible on its own (2 runs each, identical).

Consequences:
- Tests 4 and 5 of `docs/batched_restarts.md` (k = 1 identical to today; k = 4 vs k = 1 within rel 1e-5 over 50
  steps) cannot pass for any implementation that changes the summation order.
- Equivalence can be shown only per call (unit tests) and statistically (many targets).
- For the paper: one target's final LPIPS moved by about 0.04 (0.652 vs 0.614 at 520 steps) from a 1e-7
  perturbation. Single-target comparisons are noise; paired tests over many targets are required, as planned.

## 4. Prototype: three overhead cuts, monkeypatched (`lean_patch.py`, `lean_ab.sh`)
1. `compute_confidence`: one concatenation and one dot product instead of a per-parameter loop; the true side is
   cached per target.
2. `reconstruction_costs` fast path for `sim_cmpr0` with equal weights: no `topk` (the ratio-0 mask is all ones),
   true side cached.
3. No `empty_cache` per closure.

| run (CXGIA, 1 restart) | base | prototype | speed-up |
|---|---|---|---|
| 520 steps, run 1 | 192.5 s | 129.6 s | 1.49× |
| 520 steps, run 2 | 195.4 s | 117.5 s | 1.66× |
| 130 steps, trace on | 51.2 s | 33.1 s | 1.55× |

The benchmark's lean core also takes gradients only for the needed parameters, with no zero fill. That core is
**2.7× faster** than today's (333 → 124 ms for 4 restarts). Its results equal today's within 2e-7, and its image
gradient within 8e-10.

## 5. Proposed instead: lean closure (needs owner OK)
- **Key:** `fast_closure` (DEFAULT_CONFIG `false`, so golden and legacy behaviour are unchanged; `true` in
  `configs/attack/phase2_defaults.yaml`).
- **Changes:** in `src/attack/closure.py`, `costs.py` and `confidence.py`:
  - L1–L3: the three cuts above;
  - L4: gradients only for the parameters the closure reads, with no zero fill (B11's reachable target already
    drops the unreachable ones);
  - L5: no per-step `.item()` unless the trace or early stop reads it;
  - L6: the GAN-free path gets the same treatment.

  Each change is the same math as today, in one call.
- **Tests:**
  - per-call equality against the current functions, on CPU in float64 (atol 1e-10), for `sim_cmpr0`, both
    confidences and quality, the subset gradients, and the image and text closures;
  - the existing suite.

  No golden rerun: the key is off in golden (owner 2026-12-11).
- **Optional statistical check (≈ 1.5 GPU-h, owner call):** 5 proxy ids × {GIFD, CXGIA} × fast on/off at 2 600
  steps; report the paired LPIPS difference against the run-to-run spread.
- **Run keys:** `CODE_VERSION` bump; rerun S0 (≈ 0.2 h).
- **Expected:** ≈ 1.6× from L1–L3 (measured), more from L4–L5 (not measured end to end), applying to every attack
  and every machine.
- **Batched restarts → backlog.** Re-profile after the lean closure; reconsider only if the GPU is still mostly
  idle. It would need the `mome.py:817` adapter and machines with 24 GB.
