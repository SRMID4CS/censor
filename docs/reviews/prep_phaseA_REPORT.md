# prep_experiments — Phase A report (verification)

**HEAD** f4e1bfc (clean except `docs/prep_experiments.md`). **GPU** RTX 5070 Ti Laptop (driver 621.24), WSL `censor` env.
**No tracked file changed.** Probes and outputs: `captures/prep/` (scripts in `captures/prep/scripts/`, GPU runs in
`captures/prep/pa_gpu/`). Instrumentation (`pa_hook.py`) patches the attack in memory only; with CLIP off its
unexplained gradient residual is ≈ 1e-8 × matching (a self-check), and attack numbers are unchanged.
Probe setting unless stated: COCO ids 10 and 20, d6, 1 restart, **1300 image steps** (GAN: uniform 100 / layer;
≈ 10 % of the full budget), Phase-2 defaults; "CXGIA" = `cwsf` (GIFD + CLIP + CWSF, uniform; decision D2).
Evidence: [ran] measured here, [read] file:line.

## 1. V1–V8

| id | result | evidence |
|---|---|---|
| V1 patch prior | **owner decision + fix** | see §2 |
| V2 TV / image_norm | **owner decision** (TV is inert); `image_norm` = 0 for every paper preset: **pass** | §2; T9 `tests/config/test_paper_presets.py:105` |
| V3 / K1 CLIP `full` | **owner decision: the CLIP term does not do what the paper says at this budget** | §3 |
| V4 same victim / targets / seed | **pass** (by value); hash = new code (fix list) | [ran] true-gradient norm and loss identical across every method per cell: d6 id 10 = 2.5611722 / 0.91543 (5 methods, 17 runs incl. review P4), d6 id 20 = 2.6407428 (5 runs), ResNet id 10 = 6.5485287 (6 attacks) (`*_input_gradient_norm.csv`) |
| V5 metrics pixel space, LPIPS [−1, 1] | **pass** | [ran] `pa_v5_metrics.txt`: on a saved pair, PSNR 9.443624 vs ref 9.443623; LPIPS-VGG 0.630508 = explicit 2x−1 input 0.630508; Alex equal; self-pair 0. SSIM = the pytorch-ssim zero-padded window (IG / GIFD convention): 0.1316 vs 0.1119 for a valid-window Wang 2004 SSIM; equal (0.131648) with the same padding. Document, no change. |
| V6 B46 side rule | **fix** (fix list) | [read] `closure.py:41,181,356,446` use `'img' in indices`. The closure's `modality` cannot replace it: the GAN joint path passes `modality=self.modality` = `'img_txt'` to **both** closures (`joint.py:279,331,373`; set at `reconstruction_algorithms.py:229`) |
| V7 ResNet runs every attack | **pass, 3 notes** | [ran] `resnet18_full`: IG, IG+MMGIA, MSGI, GIFD, GIFD+MMGIA, CXGIA all exit 0 (`v7_*`). Notes: (a) the patch prior is applied with **patch 8** (name rule: "8" in `mome_resnet18_full`; log `[resolve] WARNING … patch_size=8`) → fix B52; (b) `--pretrained: false` (golden_set.yaml: torchvision weights not cached) — D5 asks for the pretrained setting → owner; (c) the 12 unused image transformer blocks stay in the model (65.7 M params, zero gradient) |
| V8 cross-GPU drift | **laptop half done** | [ran] reference cell `v8_cx130_laptop`: CXGIA, COCO id 10, 130 steps, 1 restart → LPIPS-VGG **0.697940**, PSNR 7.8208. Needs the same line on a second GPU type (owner: which machine) |

## 2. V1 / V2 details

**Definition** [doc GradViT Eq. 8, §3.4.1, §4.3]: R_patch = Σ_k ‖x̂[:, Pk] − x̂[:, Pk−1]‖₂ + (columns), a **plain** ℓ2
norm per boundary, weight α₁ = 1e-4. Ours (`src/attack/priors.py:11-33`): **squared** differences summed, weight
1e-5, on the victim-normalised image. Patch size comes from the victim on d6 ([ran] log `[resolve] patch_size=16
(from the victim's patch embedding …)`). The paper only names "PatchConsistency" (`main.tex:662`), so the deviation
is one sentence of text either way.

**Gradient on the image** [ran] `grad_ratios.txt`, median ratio |weighted term ∇| / |matching ∇|:

| path | phase | patch / match | TV / match | CLIP / match |
|---|---|---|---|---|
| IG, IG+MMGIA | steps < 600 | 0.03 | 4–7e-5 | 0.11–0.22 (MMGIA) |
| IG, IG+MMGIA | steps ≥ 600 | 0.21–0.37 | 0.7–2e-3 | 0.19–0.72 (MMGIA) |
| GIFD, CXGIA | steps < 600 | 0.001–0.006 | ≤ 8e-6 | 0.01–0.03 (CXGIA) |
| GIFD, CXGIA | steps ≥ 600 | 0.007–0.06 | ≤ 2e-4 | 0.04–0.14 (CXGIA) |

**On / off** (CXGIA, 1300 steps; `v1_patch_onoff.png`): LPIPS-VGG id 10 **0.599** on / 0.615 off; id 20 0.667 on /
**0.650** off. Mixed, ±0.016. Off shows slightly more 16-px block edges by eye.

**TV** = `inversefed.metrics.total_variation`, an anisotropic **mean** (not sum), so at weight 1e-4 its gradient is
10⁻⁶–10⁻³ of matching: **TV is effectively off in every preset** (inherited from the GIFD/IG code). Consequence for
the plan: X10 "−TV" and X08's λ_tv ×{0.1…10} cannot show an effect.

## 3. K1 (V3): what the CLIP term does

[ran] `k1_table.csv`, `k1_strips.png`. CLIP sims use the attack's own CLIP preprocessing; "true pair" = CLIP
cos(true image, true caption) (0.336 id 10, 0.256 id 20).

| id | attack | LPIPS-VGG | sim(recon, **true image**) end (peak @ step) | sim(recon, true caption) end | text |
|---|---|---|---|---|---|
| 10 | IG | 0.738 | **0.685** (0.689 @ 600) | 0.271 | perfect @ 261 |
| 10 | IG+MMGIA | 0.741 | 0.357 (start value 0.448) | **0.671** | perfect @ 232 |
| 10 | GIFD | 0.597 | 0.785 (0.789 @ 800) | 0.278 | perfect @ 250 |
| 10 | CXGIA | 0.599 | 0.794 (**0.860 @ 700**) | 0.432 | perfect @ 292 |
| 20 | IG | 0.834 | **0.612** | 0.206 | perfect @ 216 |
| 20 | IG+MMGIA | 0.840 | 0.253 (start 0.503) | **0.719** | perfect @ 220 |
| 20 | GIFD | 0.660 | **0.926** (@ 1200) | 0.221 | perfect @ 164 |
| 20 | CXGIA | 0.667 | 0.748 (0.876 @ 500) | 0.379 | **not perfect** (BLEU 0.60) |

1. **GAN-free (IG+MMGIA): the image is pulled to the caption, away from the true image.** CLIP sim to the caption
   reaches 0.67–0.72 (≈ 2–3× the true pair), sim to the true image halves vs IG, LPIPS is unchanged. Late, the
   λ-weighted CLIP gradient is 0.2–0.7× matching. This is image-side: `image` mode (D8 fallback) would not change it.
2. **GAN (CXGIA): no LPIPS gain over GIFD on either target** (0.599 vs 0.597; 0.667 vs 0.660). CLIP helps mid-run
   (id 10: 0.86 vs ≈ 0.75 at step 700) and then pulls generic: sim to caption keeps rising past the true pair while sim
   to the true image falls (id 20 ends 0.748 vs GIFD 0.926) — the X04 "generic pull" pattern, already at 1300 steps.
3. **Text: CLIP does not help and once hurts.** Without CLIP all 4 captions are perfect; CXGIA id 20 is not (the
   text-side CLIP gradient, λ_txt 0.01) — the co-adaptation D8 names, on the GAN path.

Caveats: 2 targets, 1 restart, 10 % budget, one dataset. It is enough to say the method's central term is not
yet doing what the paper claims; it is not enough to say it never helps.

## 4. Fixes ready to apply (waiting for your go)

| # | ledger | change | golden |
|---|---|---|---|
| A1 | **B52 new** | victim without a patch embedding (ResNet) → `resolve_patch_size` returns None, the closure skips the patch prior and logs `[gate] patch prior OFF: victim has no patch embedding` | G8 changes (it runs the 8-px prior) → new `LEGACY_PINS` key, G8 pinned |
| A2 | B46 | `_gradient_closure(…, side='img'|'txt')` passed by every caller; the 4 CLIP side tests use `side`; test with `def` and list subsets | identical (every golden / paper subset string already names its side) |
| A3 | V4 | sha256 of the true gradient (before any defence, `attack_run.py:650-652`) + its norm, per target in `target_selection.json`; aggregation (Phase B) refuses mixed hashes in a cell. Bitwise hashes differ across GPU types, so the check is per GPU type (rule from V8) | identical (record only) |

Then tests + golden, ledger rows, ROADMAP update.

## 5. Owner decisions

1. **K1 (blocking X02 / X13).** Options, cheapest first: (a) run **K1b** before Phase C: CXGIA in `image` mode and at
   λ_img ×{0.3, 1} with λ_txt = 0, plus IG+MMGIA at λ_img 0.01, same 2 targets + Flickr / CIFAR 1 each, 1300 steps
   (≈ 12 runs, ≈ 1.2 h in 2 lanes); (b) go straight to X02 (it already sweeps schedules incl. `warmup_conf` and
   `none`) and let it decide; (c) keep and report as is. Recommendation: (a) — it is cheap and decides whether the
   text-side gradient (B37 λ_txt) stays at all. IG+MMGIA is a published baseline, so its λ should match MMGIA's own
   setting rather than be tuned by us — please confirm.
2. **Patch prior form**: keep the squared variant and document it (recommended: its effect is ±0.016 LPIPS) or switch
   to GradViT's plain ℓ2 at α₁ 1e-4.
3. **TV**: document as inert and drop "−TV" from X10 and λ_tv from X08 (recommended; saves 3 × N_EVAL X10 jobs), or
   raise its weight (a new tuning question).
4. **ResNet victim**: random init (current, runs) or ImageNet ResNet-18 weights to match D5 (needs the weights in
   `fetch_assets.sh`). Keep the 12 dead image blocks (D4: legacy model code) — fine?
5. **V8**: which second GPU type, and when. The command: `python scripts/run_attack.py targets=coco_mm
   targets.flat.num_exp=1 attack.flat.restarts=1 model=fedcola_d6 attack=cwsf attack.flat.dcba.total=130
   targets.flat.target_id=10` → compare LPIPS-VGG with 0.697940.
6. §8 of the feature doc: N_EVAL (20 / 10), CENSOR in X16, RMIT clusters + internet on nodes, AWS readiness.

## 6. Owner decisions (2026-12-10) and what was applied

| item | decision | applied |
|---|---|---|
| K1 | no more runs; CLIP on both modalities at the known working level, per-side λ | λ image 0.1 / text 0.01 unchanged (B37; `EXPERIMENTS.md` §3.0 sweep: best CXGIA LPIPS 0.606 at image 0.1; text 0.01 within the 0.1-F1 noise floor). §3 stays as the record. |
| patch prior | GradViT form; never on ResNet | B53 `patch_prior_form: gradvit` (weight unchanged 1e-5; X08 sweeps ×0.1–×10, which reaches GradViT's 1e-4); B52 gate in the run loop |
| TV | keep | unchanged |
| ResNet victim | random init, the closest equivalent to d6 | new `model=resnet18_full_d6` = `mome_resnet18_full_depth6`: ResNet-18 image path (11.37 M) + the d6 text path (6 blocks, 22.4 M, same as d6); d6's image path is 11.02 M. `resnet18_full` had a 12-block text path. 6 unused image blocks stay (10.65 M, zero gradient) |
| V8 | hardware differences are fine | mixing GPU types allowed; record the GPU type (Phase B run record) |
| N_EVAL | 20 | Phase B experiment defs; backlog: ~100 targets for 2–3 main baselines if time |
| ResNet check | diagnose locally before committing ResNet runs (GIFD should work well on ResNet) | backlog item (ROADMAP) |
| CENSOR in X16 | run it | Phase C F7: adapt in a new module (D4: `defense.py` untouched; B45 lists the blockers) |
| clusters | CYBERSERVER1 primary, internet assumed; AWS secondary | Phase B profile; owner check item in ROADMAP |

Fixes A1 (B52), A2 (B46), A3 (V4) and B53 are in the working tree (not committed). Tests: 438 passed, 16 skipped
(`tests/attack/test_phase_a.py`). Smoke (`captures/prep/pa_smoke2`): ResNet-d6 runs IG+MMGIA and CXGIA with
`[gate] patch prior OFF … (B52)`; d6 logs `form gradvit`; the true-gradient sha256 is equal across methods of a cell
and its norm equals the run's `input_gradient_norm` (2.5611722).
Golden (`captures/prep/golden_phaseA`, via `run_attack`, the new keys pinned to their legacy values): vs the pre-change
capture `captures/review/golden_head`, loss / score / result / true gradient / model / RNG / init identical in all 9
completing runs (incl. G8, the ResNet run); differences only in the 2 new keys (`patch_prior_form`,
`patch_prior_vit_only`: config, reconstructor config, `config.txt`, `table_configs.csv`). G10 = the known B18 crash,
unchanged. vs `golden/`: the same as before plus these 2 keys.
