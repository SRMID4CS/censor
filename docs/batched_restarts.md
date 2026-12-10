# Feature: batched_restarts

**Type:** Performance change, phased. Each phase ends with a short report and an owner go/no-go before the next phase starts.
**Owner:** Lakith. **Written:** 2026-12-10. **Depends on:** Phase D committed (`EXPERIMENTS.md` runbook, `trace_eval_every: 250`).
**Goal:** Run the R restarts of one job (default R = 4) as **one batch of R** through the generator, victim, CLIP and loss terms, instead of R sequential batch-1 runs. Results must stay statistically the same; wall-clock per job should fall by about 2–3×.
**Why:** At batch size 1, most GPU time goes to kernel launches and small kernels (BigGAN-deep-256, ViT-S double backward, CLIP ViT-B/32). A batch of 4 costs much less than 4× a batch of 1. The Phase D dry plan is ≈ 8 400 laptop GPU-h against ≈ 720 h of capacity.

---

## 0. Decisions already made (do not re-open; flag only if something blocks)

| # | Decision |
|---|---|
| E1 | **One code path.** New key `attack.restart_batch: k` (restarts processed in chunks of k). `k = 1` must reproduce today's sequential behaviour through the **new** code. `k = R` is fully batched. There is no second, "old" path to keep in sync, except the legacy code that D4 leaves untouched. |
| E2 | **Restarts stay independent.** Nothing may reduce over the restart axis except the final "pick the best restart" step. Every loss, norm, projection, schedule and confidence value is computed **per restart**. |
| E3 | **Per-restart dummy gradients use `torch.func`:** `vmap(grad(loss_fn))` over the restart axis, with `functional_call` on the victim. Summing a batch-of-R loss and calling `autograd.grad` gives the **summed** gradient, which is wrong for gradient matching. That approach is forbidden. |
| E4 | **Optimisers:** one Adam per optimised tensor, over the stacked `[R, …]` tensor. The loss passed to `.backward()` is the **sum** over restarts, never the mean. Adam is elementwise, so this equals R separate Adams. Any non-elementwise step (global grad-norm clip, norm-ball projection, LR scheduler driven by loss) must be applied per restart. |
| E5 | **Selection unchanged:** best restart by gradient-match score, never by a ground-truth metric (MAIN_CONTEXT). GIFD `layer{l}` / `Best_first_{l}_layer` rows keep exactly today's semantics. |
| E6 | **Do not edit** the FedCola model files, `defense.py`, or anything D4 marks untouched. Wrap them instead (functional call, adapters). |
| E7 | `restart_batch` goes into the resolved config, so it changes the run key. Paper presets get `restart_batch: 4` only after the owner approves Phase 3. Golden presets stay at `1`. `result.json` records it. `aggregate.py` warns on mixed `restart_batch` within a cell, as it does for mixed GPU types. |

---

## Phase 1: Survey (no code changes)

Write `docs/reviews/batched_restarts_SURVEY.md` with file:line evidence for each item below.

1. **Restart loop map** for each attack in the plan: IG, IG+MMGIA, GIFD, GIFD+MMGIA, CXGIA, `ig_cxgia`, MSGI probes. For each attack, record:
   - where restarts are looped;
   - what state each restart owns (latent, per-layer feature maps, text embeddings, the text side's free image copy, optimisers, schedulers, CWSF state);
   - what is shared across restarts (true gradient, victim, CLIP features of anything fixed).
2. **GIFD stage flow:** after stage l, does each restart continue from its own state, or do all restarts continue from the best one? Document the current behaviour exactly; batching must keep it.
3. **Every reduction** in the step closure, with its current axis. Check at least:
   - TV;
   - patch-boundary loss;
   - the cosine cost in `reconstruction_costs` (`sim_cmpr0`) and how it sums over layers;
   - MMGIA quality `Q_m`;
   - CWSF confidence `C_m`, `C̄`, `softmax(C_m/τ)` and `λ(t)`;
   - the ILO ℓ1 trust-region projection;
   - the manifold penalty;
   - `image_norm`;
   - any `.mean()`, `.norm()`, `.max()` or `.item()` used for control flow.
   Mark each one as "per-sample OK", "reduces over batch: must change", or "scalar control flow: must vectorise".
4. **Text side:** is the text sequence a fixed shape across restarts (sequence length 10 or 20, padded)? Does length inference ever change tensor shapes mid-run? Shapes that differ between restarts block `vmap`; list any.
5. **Sign / clip / clamp steps** on gradients or variables (for example IG's `grad.sign_()` and box clamps). Elementwise ones are fine; list any that are not.
6. **Victim compatibility with `torch.func`:** in-place ops on parameters, forward hooks, `.item()` in forward, dropout, BatchNorm. FedCola-d6 should be LayerNorm only. The ResNet victim has BatchNorm: record which mode the attack uses and whether `vmap` accepts it.
7. **RNG order:** how each restart's init is drawn: BigGAN z and class vector, pixels for IG, text init, any best-of-N latent probe.
8. **Baseline profile:** `torch.profiler` over 20 steps of one CXGIA job (COCO, d6, laptop). Report the share of each step spent in BigGAN, the victim double backward, CLIP, the loss terms, and Python/launch overhead. Also report peak memory.

**Ask the owner** at the end of Phase 1: GIFD stage semantics (item 2), any shape or victim blockers (items 4 and 6), and the profile (item 8).

---

## Phase 2: Implementation

### 2.1 Batched per-sample gradient (core)
- New module `src/attack/batched_grad.py`:
  - `make_param_split(model, subset) -> (trainable: dict, frozen: dict)`. It takes the MSGI subset parameters only, so gradients are computed for the subset only.
  - `per_restart_grads(model, params, buffers, x_img[R,…], x_txt[R,…], labels, loss_fn) -> dict[name, Tensor[R, …]]` via `torch.func.vmap(torch.func.grad(...))` + `functional_call`. The result must stay differentiable w.r.t. `x_img` and `x_txt`, because the outer step backprops through it.
  - Option `chunk_size` (passed to `vmap`) to cap memory.
- `batched_cosine_cost(dummy_grads, true_grads, indices, weights) -> Tensor[R]`. It must match the current `reconstruction_costs(sim_cmpr0)` per restart, including the per-layer summation and weights.

### 2.2 Batched state and closures
- Stack per-restart variables on dim 0: latent `[R, …]`, ILO feature maps `[R, …]`, pixels `[R, 3, H, W]`, text embeddings `[R, L, D]`, the text side's free image copy `[R, …]`.
- BigGAN forward on batch R. CLIP image/text encode on batch R. The CLIP features of the true / fixed side are computed once and broadcast.
- Every term from Phase 1 item 3 returns `Tensor[R]`. The closure returns `loss_vec[R]`, then calls `loss_vec.sum().backward()`.
- CWSF and MMGIA state become per-restart tensors: `C_m[R]`, `C̄[R]`, `λ[R]`, fusion weights `[R, M]`.
- ILO trust-region projection and manifold penalty are computed per restart (norm over all dims except dim 0).
- Init: draw each restart's init **in the same RNG order as today**, one restart at a time, then stack. With `k = 1` the inits must be identical to today's.

### 2.3 Selection, outputs, trace
- Stage-end and final selection use the `[R]` gradient-match scores; the semantics are those from Phase 1 item 2.
- `trace.jsonl` keeps one row per (restart, logged step), in the same schema with the existing `restart` field. `scripts/exp/convergence.py` (X01) must run unchanged.
- `result.json` adds `restart_batch`, peak memory and wall-clock.

### 2.4 Config and planning
- Add `attack.restart_batch` (default `1`) to the attack configs, with validation `1 ≤ k ≤ restarts`.
- `plan.py` and the def tests: every def still composes. Run keys change only where `restart_batch ≠ 1`.
- OOM guard: on CUDA OOM at startup, log it and fail the job with a clear message. **Do not** silently fall back to a smaller k, because that would change the run key's meaning.

### 2.5 Tests (`tests/attack/test_batched_restarts.py`)
1. `per_restart_grads` equals a loop of `autograd.grad` (one restart at a time) on d6 and on the ResNet victim, CPU float64, atol 1e-10.
2. `batched_cosine_cost` equals the old `reconstruction_costs` per restart (CPU, float64).
3. **Independence test:** perturb restart 2's init only; restarts 0, 1 and 3 must give identical trajectories for 20 steps (CPU, deterministic).
4. **k = 1 equivalence:** on CPU with determinism forced, the new code at `k = 1` must match the golden-set outputs for the attacks covered by golden. Tolerance: exact if achievable; otherwise rel 1e-6 on loss traces, with the reason documented.
5. **k = 4 vs k = 1 on CPU:** per-restart loss traces over the first 50 steps agree to rel 1e-5, for each attack in the plan (short budget, 1 target).
6. Each term from Phase 1 item 3 has a unit test showing the restart axis is not reduced.

**Phase 2 done when:** the full suite passes (502 + new), the golden check is unchanged at k = 1, and all tests above pass.

---

## Phase 3: GPU validation and benchmark

### 3.1 Speed and memory matrix
Run a CXGIA job, a GIFD job and an IG job (COCO, d6, 1 target, 300 steps per stage or short budget) for each combination below:

| machine | restart_batch | jobs per GPU |
|---|---|---|
| laptop (5070 Ti, 12 GB) | 1, 2, 4 | 1 |
| AWS L4 (24 GB) or an RMIT 4090 | 1, 2, 4 | 1, 2 |

Report s/step per restart, job throughput per GPU-hour, peak memory and GPU utilisation. Pick the default (k, jobs per GPU) for each machine profile and write it to `configs/paths/<machine>.yaml`.

### 3.2 Result equivalence (GPU)
- Run the same 10 eval targets × {GIFD, CXGIA} × COCO at full budget, with `k = 1` and with `k = 4`, on the same GPU.
- Report mean ± sd LPIPS-VGG per method, a paired Wilcoxon test between k = 1 and k = 4, and the per-target |ΔLPIPS|.
- **Pass:** no significant difference (p > 0.05), and mean |ΔLPIPS| no larger than the run-to-run noise. Measure that noise with two `k = 1` runs on the same targets (B33: GPU runs are not bit-reproducible).

### 3.3 Update capacity
Re-run `captures/prep/scripts/pd_dry.py` with the measured per-machine throughput. Update `EXPERIMENTS.md` §0.2 and the Phase D capacity table.

**Ask the owner** at the end of Phase 3: approve `restart_batch` defaults for the paper presets (this changes run keys, so S0 and anything already run would re-run), using the speed table, the equivalence result and the new capacity total.

---

## Risks to check early

| risk | where it shows | mitigation |
|---|---|---|
| Something reduces over the batch dimension without anyone noticing (TV `.mean()`, norm over the whole tensor) | test 3 and test 6 fail | Phase 1 item 3 inventory; per-term tests |
| `vmap` refuses an op in the victim | Phase 1 item 6 | wrap the op in a `vmap`-safe adapter, or use `torch.func.functional_call` with `strict=False`; report the blocker; do not edit model files (E6) |
| Memory: R × double backward through ViT-S + BigGAN-deep-256 + CLIP on 12 GB | Phase 3.1 | `restart_batch: 2` on the laptop; `vmap(chunk_size)` |
| Scalar control flow per restart (early stop, `if C̄ > θ_on`) | Phase 1 item 3 | vectorise with masks (`torch.where`); all restarts keep the same step count, as today |
| Text length inference changes shapes | Phase 1 item 4 | pad to the maximum length and mask; otherwise keep text restarts at k = 1 and report |
| Different floating-point summation order gives small numerical drift | Phase 3.2 | statistical equivalence, not bit equivalence; drift is recorded the same way as GPU-type drift (V8) |

## Out of scope
- Mixed precision, `torch.compile`, CUDA graphs: possible follow-ups once batching lands.
- Changing the number of restarts or the budget: that is X01's job.
- Batching several targets in one job: this would break the one-job-per-(cell, target, seed) manifest model.
