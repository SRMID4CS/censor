# Experiments v1 (superseded 2026-12-10) — censor (CXGIA)

> **Historical.** The pre-revision run plan, kept for its records (§3.0 λ tuning record, §2.1 v1 cost tracker, §6
> table inconsistencies). The live runbook is `EXPERIMENTS.md` (prep_experiments Phase D). DCBA (§4.7, §4.8) was
> dropped (owner D2, 2026-12-10).

The run plan for every number, table and figure in the paper `docs/main.tex`, after the Phase-2 fixes. How to run:
`USAGE.md`. Why: `MAIN_CONTEXT.md`. Bugs: `ROADMAP.md` (ledger).

**Status (2026-12-04): every number in `docs/main.tex` must be regenerated.** All of them came from pre-Phase-2
code, and the run directories behind them have not been identified, so none can be traced to a config. Even
traced, they are not reproducible: GPU runs were non-deterministic (B33), and the GAN-free victim was unseeded
(B32). The method itself also changed:
- **CLIP term:** it now has a real gradient to the image and the text (B01).
- **Text matching:** the text is matched against the real image rather than a copy of the random initial image (B04).
- **IG optimisers:** each IG / MMGIA optimiser owns only its own modality (B05).

§1 lists what is still open before the reruns; §4 maps every paper cell to the unique run that produces it.

## 0. Contents

1. Blocking decisions before the reruns
2. Conventions: defaults, targets, budgets, cost, layout; §2.1 GPU-hour tracker and reductions
3. Calibration runs (§3.0 λ tuning record)
4. Paper items, section by section → run ids
5. The unique run list (de-duplicated) and its cost
6. Inconsistencies found in the current tables
7. Review-plan provisions
8. Before reporting anything

---

## 1. Blocking decisions before the reruns (OWNER)

These change every run. Settle them first, or the full grid has to be run twice.

| # | Item | Ledger | Effect on the plan |
|---|---|---|---|
| 1 | ~~**COCO / Flickr normalisation**~~ **fixed 2026-12-04**: the attack now de-normalises with the victim loader's own stats (0.5/0.5) | B02 | Every COCO / Flickr run changes (attack, PNGs, PSNR); old COCO / Flickr numbers are not comparable. |
| 2 | ~~**SSIM / LPIPS space**~~ **fixed 2026-12-04**: every image metric on `[0,1]` images | B03 | Old CIFAR SSIM / LPIPS could be recomputed from saved PNGs; old COCO / Flickr PNGs are in the B02 compressed space, so those need the reruns anyway. |
| 3 | ~~**`--pretrained` victim** vs the paper's "untrained network" (l.935)~~ **decided 2026-12-07: keep pretrained, correct the paper text** (no run changes). Review: MSGI with a randomly initialised embedding layer (§7) | B13 | None for the reruns. |
| 4 | **IG budget** (`attack.budget.*`, mandatory) — owner 2026-12-07: **8000 was used before**; may be redundant and may change if the architecture is simplified for the review, so it stays mandatory (no default) until then | open | C1 / C2. Fairness rule l.318 suggests 13000 (= GIFD `i_total`). |
| 5 | **CIFAR target ids**: committed 10..19 (increment 1) vs "10, 20, …, 100" | open | Every CIFAR run. |
| 6 | **`image_norm`**: 1e-6 (GIFD) vs off (IG: 0 in the config, and the GAN-free path forces it off in code); paper says shared components. The divisor bug is **fixed 2026-12-07** (B12: H·W of the real image); the term is negligible either way (≈ 8e-9 vs a matching loss of 0.15–0.3). **Decided 2026-12-07: `image_norm: 0` (off) for every paper method** | B12, T9 | None measurable; the methods now share the component. |
| 7 | ~~**`C_txt` can never reach 1**~~ **fixed 2026-12-05** (the unreachable word-embedding block is left out of matching, C_m, Q_m). Measured size small: cap 0.9999, λ(t) driven by C_img in every step (`docs/B11_UNREACHABLE_GRADIENT.md`) | B11 | No visible change expected in CWSF / CXGIA / MSGI rows; enables C_txt early stopping (#13). |
| 8 | ~~**λ_cross⁽⁰⁾** and **CLIP mode**~~ **decided 2026-12-04:** `full` mode, per-side λ, image **0.1** (`attack.clip_lambda_img`), text **0.01** (`attack.clip_lambda_txt`) | B01, B37 | Tuning record §3.0. Still open: the combination itself has not been run, so K1 (§3) is one short confirm run. |
| 9 | **DCBA (l_p, σ) per dataset and depth** | — | Set by calibration K2 (§3) or the D tables. |
| 10 | **Tuning targets**: λ and DCBA were chosen on the evaluation targets | — | Reviewers may call this tuning on test; §3 uses separate dev ids. |
| 11 | **Unrelated-pair offset k**: COCO / Flickr hold 5 captions per image on consecutive indices, so k < 5 pairs an image with **its own** image's caption | — | F1: use k ≥ 5 (and a different image) on COCO / Flickr. |
| 12 | ~~**GIFD latent projection**~~ **decided 2026-12-04: on** (basic GIFD behaviour). Every committed YAML says `true`, but the pre-fix run loop dropped the key, so all old GIFD / CXGIA numbers ran **without** it | B36 | Every GIFD-type run; asserted by test T9. |
| 13 | **Early stopping**: the paper's stop on CLIP sim > θ is not implemented, and in the sweep logs it fires only on failed (co-adapted) runs. **Implemented 2026-12-08, on by default** (owner: the GAN-free text stops at its matching-loss plateau, the GAN-path text only once the image search ends, the image runs its budget; convergence C_m ≥ θ_m is recorded with a snapshot and reported as a second result; worst case the budget; §2.1 R1) | B38 | GPU-h (§2.1 R1). Defaults set from the step-3 logging run (`captures/phase2/b38_log`, 1 target): θ 0.975 / 0.995, P 50, W 1000, δ 0.01. |
| 14 | **DCBA scope**: keep the σ ablation (U15) / DCBA at all? | — | ≈ 520 GPU-h (σ ablation only, §2.1 R3) to ≈ 1350 GPU-h (all DCBA, R4). Decide by the paper story. |

Fixed in Phase 2 and now the default for every paper preset (`configs/attack/phase2_defaults.yaml`):
- **B32:** seed 0 for every method, so all methods attack the same seeded victim.
- **B33:** deterministic GPU runs.
- **B01 / B37:** CLIP gradient to both modalities, λ per side (image 0.1, text 0.01).
- **B36:** GIFD latent projection on.
- **B02 / B03:** the victim's own normalisation; every image metric on `[0,1]` images.
- **B04 / B05:** one shared reconstruction per modality.
- **B30:** stable Flickr labels.
- **B36:** every reconstructor key reaches the reconstructor.
- **B11:** gradient matching, C_m and Q_m only on parameters the dummy input can reach (effect measured as tiny).
- **B10:** unknown confidence schedule / decay names are refused (no silent fallback).
- **B12:** the `image_norm` prior is divided by the size of the real image (any dataset), and is off (0) for every method (owner 2026-12-07); its effect was measured as negligible.

The old behaviour stays reproducible with `src/attack/constants.LEGACY_PINS` (USAGE §1).

## 2. Conventions

**A run** is one `scripts/run_attack.py` call. That means one attack × one dataset (`targets=`) × one victim
(`model=`) × the 10 targets. All runs share:
- batch size 1, `restarts: 4`, seed 0, Adam;
- cosine matching (`sim_cmpr0`), FedCola `--seq_len` 10 (CIFAR) / 20 (COCO, Flickr).

Compared methods attack the same targets and share every non-method component (test T9).

```bash
R="python scripts/run_attack.py"            # WSL + censor env; add paths=aws_g6 on the L4 box
M=fedcola_d6|fedcola_d12  T=cifar100_mm|coco_mm|flickr30k_mm
# split a run across GPUs / boxes by target (each target is an independent attack; same results):
$R ... targets.flat.target_id=<id> targets.flat.num_exp=1
```

**Targets.** COCO / Flickr: test indices 10, 20, …, 100, which are 10 distinct images. CIFAR: 10..19 today (§1 #5).

**Data on AWS.** `python scripts/fetch_data_subset.py --num-images 128` covers test indices 0..639 (USAGE §6).

**Reported numbers.**
- GIFD-based rows: `Best_first_12_layer_*` (owner decision D2).
- GAN-free rows: the `joint` row.
- Every row: mean ± SD over the 10 targets, with `n` stated.

**Output layout.** One folder per run id, `CENSOR_OUTPUT_ROOT=<root>/<run id>`, e.g. `results/U14/coco_mm/fedcola_d6/lp7_s5/`.
Each run folder records `config.yaml` (resolved), `config.txt` (command), `runtime_report.json` (git commit, seed,
determinism flags, GPU) and `target_selection.json`. Keep a `results/MANIFEST.csv` with one row per run id: run id,
command, git commit, box, status and the paper cells it feeds.

**Cost model** (measured on the RTX 5070 Ti laptop, 2026-12, Phase-2 defaults; the L4 is not measured — time the first run there).
Phase-2 overhead (`captures/phase2/b01_timing`, CXGIA, 1 target, 260 steps): pre-fix 84 s, determinism only 105 s,
new defaults 93 s (+11 %):

| Run type | Per target | Per run (10 targets) |
|---|---|---|
| GIFD-type (`gifd`, `gifd_mmgia`, `cwf`, `cwsf`, `cxgia`): 13000 steps × 4 restarts × ~0.36 s | ~5.2 h | **~52 h** |
| IG / IG+MMGIA at N = 13000: ≤ 13000 × 4 × 0.21 s | ≤ 3 h | **≤ 30 h** |
| MSGI (5000 image iterations): 5000 × 4 × 0.21 s | ~1.2 h | **~12 h** |

Short tuning runs (measured, sweep 2026-12-04: 2 targets, 1 restart, GIFD budget `dcba.total=1300`, IG budget 600):
CXGIA ≈ 15 min, IG+MMGIA ≈ 7 min on the laptop.

### 2.1 GPU-hour budget: tracker and reductions

**Rule:** re-estimate the total here after every decision that changes a run, and record actual GPU-h per run id in
`results/MANIFEST.csv`. **No run, tune or probe of an hour or more without the owner's OK.**

| Date | Estimate | What changed |
|---|---|---|
| 2026-12-04 | ≈ 3200 GPU-h (2600 GIFD-type + 560 GAN-free), laptop GPU | first full plan (§5), Phase-2 defaults incl. +11 % determinism / CLIP overhead |
| 2026-12-08 | ≈ 3000 GPU-h (2600 GIFD-type + ≈ 380 GAN-free), laptop GPU | R1 applied (B38, owner option B): GAN-free runs −32 % wall (text stops at its plateau; measured on 1 target, IG+MMGIA, `captures/phase2/b38_cmp`); GIFD-type unchanged (the GAN-path text runs its budget) |

Reduction candidates (R1 applied 2026-12-08; each is an OWNER decision, the saving is against the 3200 GPU-h above):

| Id | Candidate | Saving | Cost to the paper / caveat |
|---|---|---|---|
| R1 | **Per-modality early stopping** (B38; **implemented 2026-12-08**, on by default). Not the paper's θ on CLIP sim: that is one number for both modalities and, in the sweep logs, only crosses 0.5 in failed co-adapted runs (§1 #13). The **text** optimiser **stops at its matching-loss plateau** (GAN path: only once the image search has ended, `early_stop_gan_txt_plateau: false`, owner option B 2026-12-08) (best loss improved < δ over W steps); the **image runs its budget** (owner 2026-12-08, after the step-3 logging run; `early_stop_img_plateau: true` restores the image stop); for each side, the step where its gradient confidence C_m (attacker-observable, no ground truth) first held ≥ θ_m for P steps is recorded and its snapshot reported as a second result; worst case the fixed budget. The stopped text is frozen; the image keeps going against it. | Measured 2026-12-08 (`captures/phase2/b38_log`, 1 target): the **text** side can stop at ~25 % of its steps with no F1 loss (CXGIA 3338 / 13000, IG+MMGIA 2014 / 8000, W 1000, δ 0.01); the **image** side saves ≈ nothing safely (its gains come at the end of each GIFD layer / after each IG lr decay). Step 4 (`captures/phase2/b38_cmp`): wall time −32 % on both methods; IG+MMGIA same quality, CXGIA image −0.5 dB PSNR (the frozen text leaves a residual the image must match) → owner option B: the CXGIA text runs its budget, so **early stopping saves ≈ 32 % wall on IG-type (GAN-free) runs and ≈ 0 on CXGIA / GIFD-type runs**. | Paper text (commented l.884, l.318) argues for fixed budgets for a fair comparison; with early stopping, report the iterations used per method. θ 0.975 / 0.995, P 50, W 1000, δ 0.01 (one target). |
| R2 | **Convergence tracking → shorter fixed budgets.** Log C_img, C_txt, sim(z_i, z_t) and the per-modality matching loss every N steps (C_m is computed today only when `CLIP_confidence_loss > 0`, and only logged when sim > θ). If every method plateaus well before 13000 steps, cut `i_total` for **all** methods equally. | Linear in the cut, e.g. 13000 → 6500 halves the 2600 GIFD-type GPU-h. | Keeps fixed budgets, so fairness holds. Needs the curves from the first full runs (U10 / U13), with no extra runs. |
| R3 | **Drop the DCBA σ ablation** (U15, tables dcba_abl_d6 / d12) | 10 runs ≈ **520 GPU-h** | Loses the σ ablation; the σ = 5 D1 tables stay. |
| R4 | **Drop DCBA entirely** (U14 + U15; the "Proposed" cells become CWSF uniform = U13, extended to 3 × {d6, d12}, +2 runs) | net −26 runs ≈ **1350 GPU-h** | Removes a listed contribution (DCBA) and the tables d6/d12_dcba_sig_5, dcba_abl_*, Fig. dcba_cifar / dcba_iter. |
| R5 | Restarts 4 → 2 | ≈ 50 % of everything | Changes what every table claims; weaker best-of-restarts. |
| R6 | Fewer d12 cells (d12 only for the depth tables) | per dropped run, ~52 h | Narrows the depth claims. |

## 3. Calibration runs (before the paper runs)

The method needs λ_cross⁽⁰⁾ and DCBA (l_p, σ) before the paper's main tables can be run.
- **Dev targets:** use ids disjoint from the evaluation ids (`targets.flat.target_id=110`, same increment). This
  avoids tuning on test (§1 #10).
- **Size:** 3–5 dev targets with 1 restart are enough to rank settings.

### 3.0 λ_cross⁽⁰⁾ tuning record (done 2026-12-04, no further tuning planned)

**Setup.** `captures/phase2/b01_sweep` (summary `captures/phase2/b01_sweep_eval.txt`). d6, COCO test ids 10 and 20, 1 restart,
seed 0. GIFD-type budget `attack.flat.dcba.total=1300` (10 % of the paper's), IG budget 600 / 600. Phase-2 code
(CLIP gradient on, shared reconstruction, projection on). The CXGIA sweep is ≈ 15 min per run, IG+MMGIA ≈ 7 min.
At this point λ was one value for both sides (the knob was `attack.clip_lambda`).

**Metrics.**
- **Text F1:** token F1 of the reconstructed caption against the true caption.
- **CLIP→true:** CLIP cosine between the reconstructed image and the true image.
- **PSNR / LPIPS-VGG:** on the saved PNGs.

All values are means over the 2 targets.

| Run | Mode | λ (both sides) | Text F1 | CLIP→true | PSNR | LPIPS |
|---|---|---|---|---|---|---|
| GIFD, no CLIP (2 runs) | — | — | 0.95 / 0.85 | 0.82 / 0.85 | 16.9 / 17.1 | 0.644 / 0.625 |
| CXGIA | `full` | 0.01 | 0.85 | 0.79 | 16.6 | 0.637 |
| CXGIA (3 runs) | `full` | 0.1 | 0.56 / 0.67 / 0.70 | 0.62 / 0.63 / 0.71 | 16.7–17.6 | 0.625–0.648 |
| CXGIA | `full` | 0.3 | 0.49 | 0.50 | 16.3 | 0.639 |
| CXGIA | `full` | 1.0 | 0.31 | 0.35 | 15.3 | 0.658 |
| CXGIA | `image` | 0.01 | 1.00 | 0.80 | 16.5 | 0.637 |
| CXGIA | `image` | 0.1 | **1.00** | 0.78 | 16.8 | **0.606** |
| IG, no CLIP | — | — | 1.00 | 0.59 | 12.3 | 0.831 |
| IG+MMGIA | `full` | 0.01 / 0.1 / 0.3 / 1.0 | 0.90 / 0.52 / 0.22 / 0.15 | 0.38 / 0.25 / 0.25 / 0.24 | 11.2–12.3 | 0.829–0.839 |

**What it shows.**
- **Noise floor:** repeats of the same setting (the two GIFD rows; the three λ 0.1 rows) differ by up to 0.1 text F1
  and 0.02 LPIPS (2 targets).
- **The text-side gradient does the harm** (ledger B37). With `full`, λ ≥ 0.1 lets image and caption co-adapt: CLIP
  sim(image, caption) rises while both drift from the truth. With `image`, the caption is untouched (F1 1.00).
- **The image side at 0.1 helps:** best LPIPS of the GAN runs (0.606).
- **At 0.01 the text side is within the noise floor:** F1 0.85 vs 0.85–1.00 without text-side CLIP. Its CLIP gradient
  is small. The probe measured ≈ 2 % of the text matching gradient at λ 0.1 (`captures/phase2/b01_probe_v2`), which
  scales to ≈ 0.2 % at 0.01. That figure is linear scaling, not a measurement.

**Decision (owner, 2026-12-04):** `full` mode, per-side λ: image **0.1** (`attack.clip_lambda_img`, the term weight),
text **0.01** (`attack.clip_lambda_txt` → flat `CLIP_lambda_txt`). Code: `src/attack/closure.py:clip_side_weight`.

**Not yet shown:**
- the combination image 0.1 + text 0.01 itself (K1);
- other datasets (CIFAR, Flickr);
- dev ids (these were evaluation ids, §1 #10);
- more than 2 targets.

**If the confirm run disagrees:** fall back to `attack.flat.CLIP_grad_mode=image` with `attack.clip_lambda_img=0.1`,
the best measured setting.

| Id | What | Runs | Note |
|---|---|---|---|
| K1 | **Confirm** the chosen per-side λ (image 0.1, text 0.01): `cxgia` and `ig_mmgia`, d6, COCO dev ids (`targets.flat.target_id=110`), same short setup as §3.0 | 2 short (≈ 25 min total) | Only with the owner's OK. A wider grid only if the confirm run disagrees with §3.0. |
| K2 | DCBA: only if the D tables (§4.7) are not themselves the calibration | — | The paper presents D1/D2 *as* the calibration, so §4.7 covers it. |

## 4. Paper items → run ids

`U..` ids are the unique runs of §5. **Old** gives the current values' status:
- **redo** = must regenerate;
- **derived** = computed from other cells, no own run.

### 4.1 Fig. 1 — reconstruction examples (`main.tex:132`)
Columns: GT, IG, MMGIA, GIFD, CXGIA. Rows: CIFAR, COCO, Flickr (d6).
- **Runs:** none of its own. Take the `*_gen.png` of **one target id**, the same id for every column, from U01, U02, U10 and the final C4 cell.
- **Old:** redo.

### 4.2 Table MSGI-image d6 / d12 and Fig. `img:msgi_samples` (l.981–1011, 969)
Image subsets: Total `def` · Embedding `fedcola_img_emb` · Transformer `fedcola_img_block` · All image
`fedcola_img_block_img_emb`. Settings: 5000 image / 1000 text iterations, no priors (`attack=msgi`).
- **Runs:** U04 (paired with the text subsets, §4.3).
- **Figure:** U04 d12 CIFAR.
- **Old:** redo (B32 unseeded victim, B33, B03 SSIM).
- **Bolding:** d12 CIFAR PSNR bolds Embedding (8.8256), but Total (8.9429) is higher (§6).

### 4.3 Table MSGI-text combined (l.1016)
Text subsets: Total `def` · Embedding `fedcola_txt_emb` · Transformer `fedcola_txt_block` · All text
`fedcola_txt_block_txt_emb`. Datasets: COCO, Flickr × d6, d12. Reported: the iteration at which length / perfect match is
first reached (`label_convergence_metrics`, logged every 50 iterations).
- **De-duplication:** one msgi run optimises both modalities, so U04 pairs image subset *k* with text subset *k*:
  (Total, Total), (Emb, Emb), (Transformer, Transformer), (All, All). That gives 4 runs per dataset × depth instead of 8.
- **Caveat:** each modality's matching reads the other's current reconstruction (shared reconstruction), so a
  paired run is "both modalities isolated at level k". If you want strictly one-factor runs, keep the other modality
  at `def`; that is 8 runs.
- **CIFAR:** the CIFAR text column is not reported (template captions), but U04 CIFAR produces it anyway.
- **Old:** redo (B11 affects the Total / Embedding / All rows; B32; B33).

### 4.4 Unrelated-pair study (text only, l.1081)
- **Runs:** U16, i.e. CXGIA at the final config with `targets.flat.unrelated_target_offset=<k>`, d6, three datasets.
  The comparison is against the C4 cell on the same image ids.
- **Offset:** k ≥ 5 on COCO / Flickr (§1 #11).
- **Old:** no table in the paper; consider adding one (reviewers will ask for the numbers).

### 4.5 "Image-modality client" claim (§ELSS, l.1116)
The text says the image-modality client was compared, but **no table reports it**.
- **Option A:** add a table with U20 (IG, GIFD on `cifar100_img`) and the matching `coco_img` / `flickr30k_img` runs.
  Those targets presets do not exist yet (only `cifar100_img`, `coco_txt`).
- **Option B:** soften the sentence.
- **OWNER.**

### 4.6 Table mm_table_d6 (l.1091) — main comparison, d6

| Row | Cells | Run |
|---|---|---|
| IG | CIFAR, COCO, Flickr | U01 |
| IG + CLIP (MMGIA) | " | U02 (= d6_vs_d12_mmgia d6 rows) |
| GIFD | " | U10 d6 (= fusion_additions E1, gifd_methods GIFD d6) |
| Proposed — CIFAR "GIFD + CLIP with CWSF" (no DCBA) | CIFAR | U13 d6 CIFAR (= fusion_additions E4) |
| Proposed — COCO / Flickr "CWSF and DCBA" | COCO, Flickr | the chosen D cell (U14 / U15 d6), no extra run |

- **Proposed definition:** "Proposed" is defined per dataset (CIFAR d6 without DCBA, because DCBA did not help).
  Keep that rule explicit, or run `cxgia` everywhere (OWNER).
- **Old:** redo (all bugs above; the CLIP rows had no CLIP gradient, B01).

### 4.7 Tables d6_dcba_sig_5, d12_dcba_sig_5 (l.1248, 1269), Fig. `dcba_cifar` (l.1291), Fig. `dcba_iter`
- **Tables:** D1 = `cxgia` with `attack.flat.dcba.peak_layer ∈ {1, 7, 13}`, `attack.flat.dcba.sigma=5`, all three
  datasets, d6 and d12. That is U14 (18 runs).
- **Fig. dcba_cifar:** U14 d12 CIFAR (l_p 1, 7, 13) plus the uniform column, which is U13 d12 CIFAR (CWSF, uniform).
- **Fig. dcba_iter:** no run; it is the `gaussian_steps(13000, l_p, 5, 13)` curves (`src/config/dcba.py`).
- **Scope (OWNER):** dropping DCBA entirely (§2.1 R4) removes this section and §4.8.
- **Old:** redo.

### 4.8 Tables dcba_abl_d6, dcba_abl_d12 (l.1309, 1326)
- **Runs:** D2 = σ ∈ {3, 5, 7} at the chosen l_p. The σ = 5 cell **is** the U14 cell at that l_p, so only σ ∈ {3, 7} are new: U15.
- **Scope:** d6 covers COCO and Flickr only (CIFAR excluded, l.1304); d12 covers all three.
- **Drop candidate (OWNER):** if the σ ablation is not part of the main story, U15 goes (§2.1 R3, ≈ 520 GPU-h).
- **Captions:** both promise a comparison "against the conventional uniform", but no uniform row exists. Add one
  from U13, or fix the caption (§6).
- **Old:** redo.

### 4.9 Table fusion_additions (l.1353) — d6, uniform budget

| Row | Run |
|---|---|
| GIFD (baseline) | U10 d6 |
| CLIP with quality parameter (MMGIA) | U11 d6 |
| CLIP with CWF | U12 d6 |
| CLIP with CWSF | U13 d6 |

- **Old:** redo. Under B01 the CLIP rows differed only through the hidden weight path, which is why the old deltas were tiny.

### 4.10 Tables d6_vs_d12_ours, d6_vs_d12_mmgia, d6_vs_d12_gifd_methods (l.1130, 1154, 1181)
- **ours:** d6 = the C4 cells (§4.6); d12 = the chosen d12 D cells (U14 / U15 d12); the "Change" rows are derived.
- **mmgia:** d6 = U02; d12 = U03.
- **gifd_methods:**
  - GIFD: U10 d6 / d12.
  - GIFD+MMGIA: U11 d6 / d12.
  - CXGIA: the C4 cells for d6 and d12.
- **Old:** redo. The d6 "ours" rows currently use **different** COCO / Flickr configs from mm_table_d6 (§6).

## 5. Unique run list

One row = one run per listed (dataset × depth) = 10 targets.

| Id | Attack (preset) | Datasets × depths | Runs | Feeds | Cost each |
|---|---|---|---|---|---|
| U01 | `ig` + budget | 3 × d6 | 3 | mm_table IG; Fig. 1 | ≤ 30 h |
| U02 | `ig_mmgia` + budget | 3 × d6 | 3 | mm_table MMGIA; d6_vs_d12_mmgia d6; Fig. 1 | ≤ 30 h |
| U03 | `ig_mmgia` + budget | 3 × d12 | 3 | d6_vs_d12_mmgia d12 | ≤ 30 h |
| U04 | `msgi` (paired subsets k = 1..4) | 3 × {d6, d12} × 4 | 24 | MSGI-image d6/d12; MSGI-text; Fig. msgi | ~12 h |
| U10 | `gifd` | 3 × {d6, d12} | 6 | mm_table GIFD; fusion E1; gifd_methods GIFD; Fig. 1 | ~52 h |
| U11 | `gifd_mmgia` | 3 × {d6, d12} | 6 | fusion E2; gifd_methods GIFD+MMGIA | ~52 h |
| U12 | `cwf` | 3 × d6 | 3 | fusion E3 | ~52 h |
| U13 | `cwsf` (uniform) | 3 × d6 + CIFAR d12 | 4 | fusion E4; mm_table proposed CIFAR; ours d6 CIFAR; gifd_methods CXGIA d6 CIFAR; Fig. dcba_cifar uniform; dcba_abl uniform rows | ~52 h |
| U14 | `cxgia` l_p ∈ {1, 7, 13}, σ = 5 | 3 × {d6, d12} × 3 | 18 | d6/d12_dcba_sig_5; Fig. dcba_cifar; σ = 5 cell of dcba_abl; C4 cells if σ = 5 is chosen | ~52 h |
| U15 | `cxgia` σ ∈ {3, 7} at chosen l_p | d6: COCO, Flickr; d12: 3 datasets | 10 | dcba_abl d6/d12; C4 cells if σ ≠ 5 | ~52 h |
| U16 | `cxgia` final config, unrelated offset k | 3 × d6 | 3 | unrelated-pair study | ~52 h |
| U20 | `ig`, `gifd` on image-only clients | per §4.5 | 2–6 | image-client claim (optional) | ≤ 52 h |

**Total:**
- **GIFD-type:** 50 runs × ~52 h ≈ **2600 GPU-h**.
- **GAN-free:** 9 × ≤ 30 h + 24 × 12 h ≈ **560 GPU-h**.
- **Overall:** ≈ **3200 GPU-h** on this laptop GPU (≈ 130 GPU-days). Plan per-target splitting across boxes (§2) and time an L4 first.
- **Cutting cost (OWNER):** candidates R1–R6 with their savings in §2.1 (early stopping, shorter fixed budgets, dropping the σ ablation or DCBA, fewer restarts, fewer d12 cells). Keep the §2.1 tracker current.

**Commands.**
```bash
for T in cifar100_mm coco_mm flickr30k_mm; do
  $R model=fedcola_d6 targets=$T attack=ig       attack.budget.img_max_iterations=<N> attack.budget.txt_max_iterations=<N>   # U01
  $R model=fedcola_d6 targets=$T attack=ig_mmgia attack.budget.img_max_iterations=<N> attack.budget.txt_max_iterations=<N>   # U02 (d12: U03)
  for M in fedcola_d6 fedcola_d12; do
    $R model=$M targets=$T attack=gifd                                                     # U10
    $R model=$M targets=$T attack=gifd_mmgia                                               # U11
    for P in 1 7 13; do $R model=$M targets=$T attack=cxgia attack.flat.dcba.peak_layer=$P attack.flat.dcba.sigma=5; done   # U14
    for k in "def def" "fedcola_img_emb fedcola_txt_emb" "fedcola_img_block fedcola_txt_block" \
             "fedcola_img_block_img_emb fedcola_txt_block_txt_emb"; do set -- $k
      $R model=$M targets=$T attack=msgi attack.flat.img_indices=$1 attack.flat.txt_indices=$2; done          # U04
  done
  $R model=fedcola_d6 targets=$T attack=cwf                                                # U12
  $R model=fedcola_d6 targets=$T attack=cwsf                                               # U13 (+ CIFAR d12)
done
# U15: for S in 3 7: $R model=$M targets=$T attack=cxgia attack.flat.dcba.peak_layer=<chosen> attack.flat.dcba.sigma=$S
# U16: $R model=fedcola_d6 targets=$T attack=cxgia <final dcba> targets.flat.unrelated_target_offset=<k>
```

**Order:**
1. §1 decisions.
2. K1 (confirm the per-side λ, owner OK).
   Log C_m on the first full runs (R1 / R2): `attack.flat.early_stop=trace` writes the per-step match loss and C_m per optimiser to `early_stop_<target>.json` (B38; owner OK for the run).
3. U10 and U13 d6 (baselines, and the first L4 timing).
4. U14 / U15 (fixes C4).
5. U01–U03, U11, U12.
6. U04.
7. U16.
8. The d12 runs.

## 6. Inconsistencies found in the current tables (2026-12-04)

1. **IG + CLIP, d6 COCO** has two different rows: mm_table_d6 gives 10.2989 / 0.0056 / 0.8425 / 1.1372, while
   d6_vs_d12_mmgia (d6) gives 9.3348 / 0.0042 / 0.8600 / 1.2288. CIFAR and Flickr agree.
2. **"Proposed" is configured differently across tables (d6 COCO / Flickr).**
   - mm_table_d6 and gifd_methods use the best D2 cell: COCO σ = 7 (20.2741 ≈ 20.2740) and Flickr σ = 3 (18.7379).
   - d6_vs_d12_ours (d6) uses σ = 5: COCO 20.2397, Flickr 18.6638.
   - So the "Change" percentages are computed against a different configuration than the main table.
3. **σ choice vs text.** The text (l.1306) says σ = 5 is "generally" best, but the d6 table's best is σ = 7 (COCO) and σ = 3 (Flickr).
   The committed `targets.dcba.sigma` is 5 everywhere.
4. **dcba_abl captions.** Both captions say "σ set to 5, 7 against the conventional uniform", but the tables show σ ∈ {3, 5, 7} and no uniform row.
5. **MSGI-image d12 bolding.** CIFAR PSNR bolds Embedding 8.8256, but Total 8.9429 is higher.
6. **Hardware.** The paper says NVIDIA A10 (l.935); the reruns are on AWS L4 / RTX 5070 Ti. State the new hardware.
7. **"Untrained network"** (l.935) vs `--pretrained` image path (B13).
8. **Image-modality-client claim** has no table (§4.5).

## 7. Review-plan provisions

Review experiments will be added here as R-ids. Each needs:
- a question;
- the cells it adds;
- its runs (new `U..` or reuse);
- its cost.

What can already be reused without new compute:
- **Per-target outputs** of every U-run: `*_gen.png/.txt`, `table_Metrics*.csv`, intermediate images.
  - **Use for:** new metrics such as CLIP alignment or offline SSIM/LPIPS (B03), per-target statistics, significance tests.
- **CLIP-alignment evaluation** of saved reconstructions: the evaluator script used for B01 (to move into `scripts/` when needed).
- **Old-behaviour comparisons:** `LEGACY_PINS` (+ `attack.clip_lambda_img=0.01 attack.clip_lambda_txt=same`, the old seeds) rerun the pre-fix method for
  "what changed" answers.

Likely reviewer asks, with the cheapest plan for each:

| Likely ask | Plan |
|---|---|
| Variance over seeds | Repeat the C4 and baseline cells with `attack.flat.set_seed ∈ {1, 2}`. That is +2× those runs only. |
| Defences (noise / clipping / compression) | `defense_method` / `defense_setting` flat keys, on the final CXGIA config, d6. |
| Batch size > 1 | Blocked: the B22 gate refuses `num_images > 1`. Needs the batched CLIP / ys paths built first. |
| Other victims / depths | `model=resnet18_full`; d2 is registered (`mome_small_patch16_depth2`) but has no `model=` preset yet. |
| Text metrics (BLEU / ROUGE) | Already written per run (`table_Metrics_Text.csv`): caption-only scores for the reported entry and for every result entry, plus the per-restart length / exact-match steps on both joint paths (B16, B40, fixed 2026-12-09); `num_images > 1` stays blocked (B22). B41: the paper calls the text "near-perfect", but CXGIA on COCO id 10 reached F1 0.70; check on the paper runs. |
| λ / τ sensitivity | §3.0 is the existing record; per side via `attack.clip_lambda_img` / `attack.clip_lambda_txt`. `CLIP_text_tau` (default `auto` = 1/√d) via `attack.flat.CLIP_text_tau=<x>`. |
| Component ablation of the fix | `attack.flat.CLIP_grad_mode=image` (image-only CLIP) vs `full`. |
| Pretrained victim / inflated MSGI SSIM (B13, owner 2026-12-07) | The paper keeps the pretrained victim (text at l.935 to be corrected). The MSGI claim that embedding gradients inflate SSIM (l.977) may come from the pretrained image embedding: rerun the MSGI image table with a **randomly initialised embedding layer** (patch embedding; ResNet embedding too, cf. the pending section l.1419). Needs a way to re-initialise only the embedding layer (not built yet). Cover in the related-work discussion as well. |

## 8. Before reporting anything

- Report `Best_first_12_layer_*` for GIFD-based rows (owner decision D2); state `n`; mean ± SD.
- **Same targets** across compared methods (`target_id`, `target_id_increment`, `num_exp` identical; test T9).
- **Shared components** across compared methods: victim, `--pretrained`, seq_len, matching objective, TV / patch /
  image-norm weights, restarts, seed, total budget, CLIP mode and λ (test T9).
- **Ledger:** check the open high-severity items before reporting (B02 / B03 are fixed: runs before 2026-12-04 have COCO / Flickr PSNR in a compressed space and SSIM / LPIPS on normalised tensors).
- **Determinism:** with `deterministic: true` a rerun on the same box and software reproduces a run. Across GPUs / driver versions it
  may not, so compare methods within one environment (`runtime_report.json` records it).
