# Feature: review_implementations

**Type:** Investigation only. Read, run tests and small probes, then report. **Do not change source, configs or results.**
**Owner:** Lakith. **Requested:** 2026-12-09. **Deadline context:** TDSC major revision is due 9 Jan 2027.
**Output:** `docs/reviews/review_implementations_REPORT.md` (format in §8). That report is the only file you write; scratch probes go under `captures/review/`.

---

## 0. Why this review exists

The TDSC paper (`docs/main.tex`) received a major revision. The response plan is fixed (summary in §2). Most of it needs **new or re-run experiments**. Two things have to be known before any run starts:

1. **What changed since the paper's results were produced.** This covers the Phase-1 refactor, the Phase-2 bug ledger in `ROADMAP.md`, and any later fixes. Which paper tables and figures are invalidated, and must therefore be re-run?
2. **What the code base can do today** against each planned experiment. For each one: exists, partial or missing, plus effort and risk.

The owner will discuss your report with a planning assistant, then issue implementation specs. **Do not start implementing.**

## 1. Rules

- Follow `CLAUDE.md` (environment, WSL/conda `censor`, deletion rules).
- **Read-only on tracked files.** Allowed:
  - `python -m pytest tests -q`
  - golden verification
  - short probe runs (CPU or local GPU, ≤ ~10 min each) whose outputs go to `captures/review/`
- Cite evidence as `path:line` at the current HEAD, and give the commit hash once at the top of the report.
- For every claim, say how you know it: **read** (code inspection), **ran** (probe/test output) or **doc** (taken from ROADMAP/USAGE/EXPERIMENTS without checking). Prefer *ran* for anything that affects numbers.
- If something is ambiguous, list it under **Owner decisions** (§7). Do not resolve it silently.
- Keep the report terse: tables and bullets, no prose padding.

## 2. Context: revision decisions that constrain the code

| ID | Decision (final) | What it needs from the code |
|---|---|---|
| R1-M1 | Automate MSGI: short probe inversions on proxy data per candidate layer subset, select by **proxy LPIPS**; validate rank stability (probe vs converged); transfer across ≥2 architectures | subset enumeration, short-budget runs, LPIPS on [0,1] images, ≥2 victims |
| R1-M2 | Operational intrinsic/extrinsic characterisation; factorial **image-grad × GAN × CLIP**, including IG+CLIP and a "prior-only" cell (no image gradient matching; CLIP driven by the recovered text) | toggles for each factor; a working CLIP gradient path (see B01) |
| R1-M3 | Minimal ablation: CWSF schedule variants (none / constant / time-cosine / current exp-confidence / **new** confidence-gated warm-up→decay / MMGIA quality); DCBA uniform vs Gaussian. **Owner may drop DCBA tuning or DCBA entirely** (§5) | configurable λ_cross schedule; logging of λ(t), confidences, CLIP sim |
| R1-M4 | Mostly written; the single experiment is batched gradients B∈{4,8} as the aggregation proxy | batch support (shared with R1-M6) |
| R1-M5 | Leave-one-out of MSGI / CLIP / CWSF / DCBA / each loss term | independent toggles |
| R1-M6 | Grid: B∈{1,4,8} × model state {untrained, partial, converged} × attacks {IG, MMGIA, GIFD, CXGIA} × ≥2 archs × 3 datasets, n = 10–20 (target 50) | batching, trained checkpoints, arch variants, throughput |
| R1-M7 / m7 | Per-loss magnitude logging (raw + weighted) every run; one-at-a-time sweep of the new weights ×{0.1,0.3,1,3,10} on 1 arch / 1 dataset | logging hooks; sweepable weights |
| R1-m8 | Analytical complexity only | where each component's cost sits (CLIP fwd/bwd per iteration) |
| R2-W1 | Claim narrowed to "extra cross-modal leakage channel" (Δ_CLIP); image-only client comparison only if cheap | IG+CLIP cell; unimodal image client on the same victim (optional) |
| R2-W2 | LPIPS primary; paired stats; GIFD-vs-CXGIA margin across harder settings | correct metrics (B02/B03); paired targets/seeds |
| R2-W3 | Defence sweep without utility: **Censor + DP** (clip + Gaussian on the shared gradient), 3 strengths | defences adapted to FedCola MM path |

Planned new setup (C0):
- Cheaper victims: reduce depth/width or swap FedCola's middle blocks for other architectures.
- Convergence monitoring instead of fixed oversized budgets.
- All results mutually comparable: same targets, seeds and victim per cell.

## 3. Part A: Change audit and re-run impact

### A1. Change inventory
1. List every behaviour change between the paper's result-producing code and HEAD:
   - The tag `tdsc-before-refactor-v1`, if that is the code that produced the paper numbers. If it is not, say which commit or config did, as far as you can determine.
   - Group the changes as: refactor (behaviour-preserving, golden-proven), bug fixes applied, config/default changes.
2. Confirm the refactor claim. Run the golden verification at HEAD and report the result.

### A2. Bug ledger status
For **every** ledger row B01–B34 (plus anything new you find), fill:

| id | still present at HEAD? (ran/read) | changes numbers of which paper tables/figs | fix effort S/M/L | blocks which planned experiment (X-ids, §6) |
|---|---|---|---|---|

Give extra attention to these. Verify each with a probe where possible:
- **B01** (CLIP term passes no gradient to image/text). If true, every "+CLIP", MMGIA, CWF and CWSF row in the paper measured something other than a CLIP regulariser. Show the evidence:
  - `requires_grad` / `grad_fn` on the CLIP term;
  - the gradient norm w.r.t. the latent / pixels / text embedding with the CLIP term on vs off.
- **B02 / B03** (normalisation mismatch; metrics on normalised tensors). Quantify the effect on 1–2 saved reconstructions: old metric vs corrected [0,1] metric.
- **B04, B05, B11** (text-side CLIP uses the dummy image; GAN-free optimisers own both modalities; `C_txt` < 1 always). What each does to CWSF confidences and to IG/MMGIA rows.
- **B13** (ImageNet-pretrained image path vs the "untrained" claim). Which flag the paper runs used, and what "untrained" would actually mean in the code.
- **B32 / B33** (unseeded GAN-free victim; GPU nondeterminism). Are the GAN-free and GAN-based rows attacking the same victim weights?
- **B07** (DCBA text budget uses `index*steps`).
- **B22** (`num_images > 1` silently wrong).

### A3. Re-run impact table (main deliverable of Part A)
One row per paper table/figure:

| paper item | valid as-is? | invalidated by (bug/changes) | must re-run? | note |
|---|---|---|---|---|

Cover all of these items:
- Tables I–IV (descriptive)
- Tables V–VII (MSGI)
- Fig 4
- Unrelated-pair study (Sec V-B text)
- Table VIII and Fig 1 (main)
- Tables IX–XI (depth)
- Tables XII–XV and Fig 6 (DCBA)
- Table XVI (CWSF evolution)

Also check the per-dataset tuning visible in the results workbooks:
- CLIP weight 0.01 / 0.1 / 0.05 per dataset
- l_p L13 vs L7, and σ per dataset

Do the committed `targets.dcba` / `attack` configs encode per-dataset tuning? List every value that differs by dataset.

## 4. Part B: Readiness per capability

For each capability report: **status** (exists / partial / missing), **where** (`path:line`), **what is missing**, **effort** (S ≤ ½ day, M 1–2 days, L > 2 days), **risk**, and **how to test it**.

| cap | capability | specific questions |
|---|---|---|
| C1 | Victim zoo / architecture variants | 1. What victims exist (`fedcola_d6`, `fedcola_d12`, `resnet18_full`, ResNet image embedding…)? 2. **Architecture check:** the paper says embeddings → *modality-agnostic shared* transformer blocks; `MAIN_CONTEXT.md` says *one transformer stack per modality*. Which is true in `mome.py`? Give the block/parameter layout for d6. 3. How hard is it to (a) reduce depth/width (e.g. d2, d4, smaller embed dim), and (b) swap the middle blocks for another architecture (e.g. MLP-mixer or CNN-style blocks) behind a config switch? 4. Do MSGI subset names (`fedcola_img_emb`, `fedcola_img_block`, …) generalise to new victims, or are they hard-coded? |
| C2 | Batch size > 1 | 1. What breaks beyond the B22 gate (CLIP fusion, `ys`, text dummy shape, label handling, metrics)? 2. How are reconstructed image/caption pairs matched to ground truth (permutation-invariant metric, Hungarian on LPIPS, or known pairing)? 3. Effort to support B ∈ {4, 8} for IG, MMGIA, GIFD and CXGIA. |
| C3 | Trained victim checkpoints | 1. Is there FedCola training code in the repo (or upstream FedCola) usable for each dataset? 2. Effort to produce partial and converged checkpoints, and the load path (`model_load_dir`). 3. Rough training time on an RTX 5070 Ti (12 GB). |
| C4 | Convergence monitoring / budgets | 1. Current budgets per method (IG budget is owner-mandatory; GIFD `i_total = 13000`; `txt_max_iterations = 30000`; `restarts: 4`). 2. Is there a plateau/early-stop hook? 3. Where would one go (GIFD per-layer stages vs IG loop)? 4. What does `Best_first_12_layer` selection mean for early stopping? |
| C5 | Logging hooks | Are these available per iteration: each loss term raw + weighted, λ_cross(t), per-modality confidence, fusion weights, CLIP image–text similarity, LPIPS-to-GT trajectory, wall-clock? What exists vs what is missing, and is there a cheap hook point? |
| C6 | CWSF schedule variants | 1. Where λ_cross(t) and the fusion weights are computed (`src/attack/confidence.py`, `cross_modal.py`?). 2. Can none / constant / cosine(t) / exp-confidence / warm-up→decay / MMGIA-quality be added as one config enum? 3. Does B10 (silent fallback to average) affect this? 4. Does a warm-up variant need a threshold on `C_min`, and is `C_min` meaningful given B11? |
| C7 | Factorial toggles (R1-M2) | Can these run independently: IG, IG+CLIP, GIFD, GIFD+CLIP (with and without CWSF), and **prior-only** (image updated only by CLIP + GAN/TV with no image gradient-matching term)? What is missing? |
| C8 | Automated MSGI | 1. What exists for subset selection (`img_indices` / `txt_indices`)? 2. Can subsets be enumerated programmatically from a victim? 3. Can a short probe run plus LPIPS ranking be scripted on top of `run_attack.py`? |
| C9 | Unrelated-pair study | `targets.flat.unrelated_target_offset`: does it work at HEAD on all three datasets? |
| C10 | Unimodal image client (optional, R2-W1) | Do `cifar100_img` and an image-only FedCola client run (B18 / B26 / B31)? Is it the same architecture minus the text path? |
| C11 | Defences | 1. Censor and DP implementations: where, and are they wired into the MM / joint path? 2. Which gradient do they perturb (the full list or per modality)? 3. How is strength parameterised? 4. What is the CENSOR-specific cost per attack? 5. B23 (`torch.manual_seed(123)` at import) and B29 (`'None'` string) interactions. |
| C12 | Metrics and statistics | 1. Are PSNR/SSIM/LPIPS computed on [0,1] tensors after the B02/B03 fixes? 2. Is the LPIPS backbone (VGG/Alex) consistent? 3. Text metrics (exact match, iterations-to-length/perfect; B16)? 4. Is there an aggregation script producing mean ± sd per (method, dataset)? Paired tests? |
| C13 | Run registry | Do `runtime_report.json` / `config.yaml` / `target_selection.json` already give everything for a one-row-per-run CSV (§9)? What is missing (instance name, key metrics, stop iteration)? |
| C14 | Reproducibility | Seeds per RNG; same victim weights and same targets across methods for a given cell (B32); GPU determinism option (B33) and its speed cost. |
| C15 | Throughput | Wall-clock per single attack at HEAD (local GPU) for IG, MMGIA, GIFD and CXGIA on d6, one dataset, B = 1. Take this from a short probe and extrapolate to full budget. Also give peak GPU memory and whether d12 or B = 8 fits in 12 GB. |

## 5. DCBA: give the owner the facts to decide

The owner may (a) keep DCBA with fixed defaults and no tuning, or (b) drop it. Report:
- The code paths DCBA touches (`steps` generation, `targets.dcba`, B07 text-budget coupling).
- Whether "uniform `[1000]*13`" is exactly the GIFD baseline at an equal total budget.
- What removal would mean: config keys to remove, tests (T1) and golden presets affected.
- Whether any other component depends on DCBA's schedule (e.g. CWSF timing relative to ILO layer stages).

## 6. Part C: Readiness per planned experiment

Fill this table for every row. Valid status values: **ready** / **ready after fix X** / **needs impl Y** / **blocked**.

| X-id | experiment | needs caps | status | blockers (bug/cap ids) | est. wall-clock per run (from C15) |
|---|---|---|---|---|---|
| X00 | Regression check: reproduce 2–3 old d6 numbers after fixes | C12, C14 | | | |
| X01 | Timing + convergence calibration per attack × arch | C4, C5, C15 | | | |
| X02 | CWSF schedule ablation (6 variants) | C6, C5 | | | |
| X03 | DCBA uniform vs Gaussian (**optional**, §5) | — | | | |
| X04 | Generic-pull diagnostic (CLIP sim vs LPIPS trajectory) | C5 | | | |
| X05 | Image MSGI probes (subsets × archs × proxy sets) | C8, C1 | | | |
| X06 | Text MSGI (iterations to length/perfect) | C1 | | | |
| X07 | MSGI transfer (calibrate on proxy, apply held-out) | C8 | | | |
| X08 | Sensitivity sweep (new weights, α, τ; σ/l_p only if DCBA kept) | C5 | | | |
| X09 | Factorial image-grad × GAN × CLIP incl. prior-only | C7 | | | |
| X10 | Leave-one-out (MSGI / CLIP / CWSF / DCBA / TV / patch) | C7 | | | |
| X11 | Unrelated-pair study | C9 | | | |
| X12 | Unimodal image vs multimodal (optional) | C10 | | | |
| X13 | Main table B = 1 untrained (IG, MMGIA, GIFD, GIFD+MMGIA, CXGIA) | C12, C14 | | | |
| X14 | Batch sizes B = 4, 8 | C2 | | | |
| X15 | Trained models (partial, converged) at B = 1 | C3 | | | |
| X16 | Defence sweep (Censor ×3, DP ×3) | C11 | | | |

## 7. Owner decisions to surface

List each as: **decision**, options, your recommendation, consequence. At minimum, re-confirm these existing open items: B01 / B04 / B05 / B11 / B13 / B32 (seed 123) / B33, `image_norm` sharing, the IG budget, CIFAR target ids (10–19 vs 10, 20, …, 100). Add any new items you find, for example:
- What does "untrained" mean (fully random vs ImageNet-pretrained image path)?
- The text-pairing approach for B > 1.
- Which victim variants are cheapest.

## 8. Report format (`docs/reviews/review_implementations_REPORT.md`)

1. **Header:** HEAD commit, date, environment (GPU, torch), and the tests/golden result.
2. **TL;DR:** ≤ 10 bullets. The most important items: which paper results are invalid, the top blockers, the cheapest path to X13.
3. **A1–A3** tables (§3).
4. **C1–C15** table (§4), one row per capability, with sub-answers as bullets under it.
5. **DCBA facts** (§5).
6. **X00–X16 readiness** table (§6).
7. **Proposed implementation order:** a dependency-ordered list of fixes and implementations, each with effort and the X-ids it unblocks. Do not design the fixes in detail; one line each.
8. **Owner decisions** (§7).
9. **Probe log:** command, output directory, finding.

Target length: what the tables need. No narrative sections beyond the TL;DR.

## 9. Reference: planned run registry (for C13)

One row per run, appended automatically later. Check what can already be filled from existing run records:

```
Run ID | Exp ID | Date | Instance | Git commit | Config file | Arch | Dataset | Attack | B | Model state | Defence | Strength | Seed | Sample idx | Iters (stopped at) | Wall-clock (min) | LPIPS-VGG | LPIPS-Alex | PSNR | SSIM | Text exact | Key result | Output dir | Status | Notes
```

Planned run naming: `{exp}_{arch}_{dataset}_{attack}_b{B}_{state}_{defence}{strength}_s{seed}`, e.g. `X13_a2_coco_cxgia_b1_untr_none_s0`.
