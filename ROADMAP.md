# censor (CXGIA) Roadmap

This file is the persistent project context for humans and LLM agents: done / in progress / future, the
Phase-2 bug ledger, and the output layout. Update it at the end of each implementation day. For the
research concepts see `MAIN_CONTEXT.md`; for commands see `USAGE.md`.

## Project end goal

A reproducible, model-agnostic multimodal gradient-inversion codebase whose every reported number for the
CXGIA paper (`docs/main.tex`) can be regenerated from one command per table cell, with the claims it rests on
asserted before compute.

## Current objective (narrowed scope)

The practices migration of `docs/REPO_PRACTICES_TRANSFER.md`: **Phase 0** (survey, docs, golden baseline) →
**Phase 1** (behaviour-preserving refactor; hardcoded dims/sizes become config-level or inferred) →
**Phase 2** (ledger fixes, one per commit, each measured).

- Building blocks (locked): FedCola victims from `FedCola/src/models/mome.py`; BigGAN-deep-256; CLIP ViT-B/32;
  `bert-base-uncased` tokenizer; cosine gradient matching (`sim_cmpr0`).
- Explicitly out of scope: CENSOR defences, GGL / GIAS / Yin / StyleGAN2 / FedAvg paths, `run_rec.py`. They
  stay **untouched** (owner decision D4, 2026-11-26): not moved, not deleted, not refactored, only noted.
- Reproducibility (locked): golden baseline on CPU with determinism forced (`scripts/capture_golden.py`).
- Environment (locked): WSL Ubuntu + `censor` conda env locally; AWS g6.xlarge (L4) for full runs.

## Status snapshot

### Completed
- **Phase 0a survey (2026-11-26)** — `docs/PHASE0_SURVEY.md`: entry points, config→consumer map, model and
  data paths, RNG order, 29 suspected bugs with file:line evidence, hardcoded-value inventory, paper↔code
  discrepancies. Measured with read-only probes (CLIP gradient, normalisation pair, pretrained load,
  None-grad parameters, DCBA list regeneration).
- **Owner decisions (2026-11-26):** D1 golden without real COCO/Flickr data → synthetic layout fixtures;
  D2 reported row = `Best_first_*`; D3 `hydra-core 1.3.2` + `omegaconf 2.3.0` installed in `censor`;
  D4 untouched legacy code stays untouched; D5 work on branch `vm-alpha-FedCola`, baseline tag
  `tdsc-before-refactor-v1` (= `528f595`, set by the owner).
- **Phase 0b docs skeleton (2026-11-26)** — `README.md`, `MAIN_CONTEXT.md`, `ROADMAP.md`, `USAGE.md`,
  `EXPERIMENTS.md`, `docs/README.md`, `CLAUDE.md`.
- **Phase 0c golden tooling (2026-11-26)** — `tests/golden/golden_set.yaml` (10 runs),
  `scripts/make_synthetic_fixtures.py`, `scripts/capture_golden.py`, `scripts/verify_refactor_equivalence.py`.
  Capture: see "In progress".

- **First golden attempt (2026-11-26) — invalid, kept at `captures/phase0/attempt1_invalid*/`.** It found three
  things: (1) committed unimodal/text YAMLs crash on missing keys → B31; golden runs now complete them with
  an explicit, listed `add_keys` block; (2) GAN-free runs attack a different random victim every time → B32;
  the capture wrapper now seeds the *global* numpy/python RNG to 0 before the entry runs, which pins that
  draw while still executing the `set_seed: None` path; (3) per-row CSV names embed the timestamped
  `exp_name` → the verifier now normalises it. The Flickr fixture run passes `--reduce_samples 24`
  (Flickr raises if the train split is smaller than `reduce_samples`; the train split is not attacked).
  Those two `captures/phase0/attempt1_invalid*` directories can be deleted by the owner.

- **Golden baseline captured (2026-11-26)** — `golden/` (10 runs, 96 MB, CPU, 8 threads, git `528f595` +
  uncommitted docs/tools; no source file changed). Noise floor: re-capture `captures/phase0/noise_floor/` →
  `scripts/verify_refactor_equivalence.py golden captures/phase0/noise_floor` = **`RESULT: IDENTICAL (10/10 runs)`**
  (report: `captures/phase0/noise_floor/EQUIV_REPORT.txt`). G10 records the B18 `UnboundLocalError` at
  `reconstruction_algorithms.py:1004` as intended. Wall time per run 5–97 s. **Phase-0 exit gate met.**

- **Phase-1 plan confirmed (owner, 2026-11-26):** P1-D1 = legacy entry scripts become thin shims over one
  shared pipeline; P1-D2 = reconstructor module split is in Phase 1; B32 = give GAN-free runs an explicit
  seed 123 in Phase 2.
- **Phase-1 step 1 done (2026-11-26) — config tree + legacy adapter.** New, additive only; no attack-path
  source changed (`git status`: only new `src/`, `configs/`, `tests/config/`), so the golden baseline is
  preserved by construction (formal verifier runs at step 2). Added: `configs/` Hydra tree
  (`default_attack.yaml`, `paths/{local_wsl,aws_g6}`, `experiment/golden_G1..G10`), `src/config/`
  (`compose`, `legacy` adapter with `legacy_base`+`override`+`dcba`→`steps`, `dcba` generator, `validate`),
  and tests. **T1** DCBA regeneration (all 15 committed lists, L1=0) and **T2** adapter equality
  (compose `experiment=golden_G<n>` → `to_legacy` == `golden/G<n>/config.yml` + argv, all 10) pass.

- **Phase-1 step 2 done (2026-11-26) — Hydra entry point + pipeline seam.** Added `scripts/run_attack.py`
  (compose `configs/` → `to_legacy` → `validate_legacy_cfg` → run) and `src/pipeline/attack_run.py`
  (`run_via_legacy`: step-2 seam that executes the *unchanged* legacy entry with the composed config; the
  verbatim body extraction is step 3). Still additive — no attack-path source changed. `_meta.entry` picks
  the legacy entry; `experiment` is now a defaults-list group (`experiment=golden_G1`, no `+`). Proof:
  T2 gives config+argv identity for all 10; end-to-end, G1 (joint path) through `run_attack.py` reproduced
  golden G1's `Best_first_12_layer_psnr` exactly, and G6 (unimodal `run_mm_rec` path) produced a
  byte-identical `table_Metrics.csv`. `validate_legacy_cfg` narrowed to the one dangerous case (GAN-based
  with empty `steps`/`lr_io`); reconstructor keys stay backfilled by the legacy `_validate_config`.

- **Phase-1 step 3 done (2026-11-26) — one shared run loop; legacy entries are shims (P1-D1).**
  `src/pipeline/attack_run.py` was *generated* from `run_joint_mm_rec.py@528f595` (imports, helpers, parser
  and the `__main__` body copied verbatim; body → `run(args, variant)`), with the six places where
  `run_mm_rec.py` differed put behind `variant` (`joint` | `mm`): the `optim: joint` config branch, the true
  gradient (allow_unused + None→0 vs plain), the gradient norm, the reconstructor class, `labels_to_support`,
  and the labels passed to `reconstruct()`. `run_joint_mm_rec.py` / `run_mm_rec.py` are now 13-line shims
  (`main(variant=...)`); CLI and YAML unchanged, so all `run-*.sh` still work. `scripts/run_attack.py` now
  calls the loop directly (`src/pipeline/hydra_run.run_flat`, no runpy); `_meta.entry` → `_meta.variant`.
  `scripts/capture_golden.py --via run_attack` captures through the Hydra entry. The parser has one
  definition (`attack_run.build_parser`, also used by T2). **Proof: `golden: 10/10 identical` via the legacy
  shims (`captures/phase1/step3_legacy/`) and `10/10 identical` via `run_attack.py` (`captures/phase1/step3_hydra/`)** — model
  weights, RNG digests, true gradients, inits, every loss value, results, CSVs and PNGs; G10 still records
  the B18 `UnboundLocalError`. Tests: 24 passed.

- **Phase-1 step 4 done (2026-11-26) — geometry read from the artifacts + preflight gates.**
  `src/models/resolve.py`: `resolve_txt_shape` (dummy caption = `(seq_len, model.embed_dim)`, checked against
  the victim's text position table) and `resolve_patch_size` (from the ViT patch embedding) replace the
  dataset-name `(10|20, 384)` rule and the `--model_name` substring rule. Each returns the victim's value when
  it equals the legacy rule (every golden run, every paper config) and otherwise keeps the legacy value with a
  WARNING naming B24 / B08 — switching to the inferred value is the Phase-2 fix. `src/attack/gates.py`:
  `batch-size-1` (B22), `subset-non-empty`, `generator-geometry` (BigGAN z_dim 128 / 1000 classes / 13 layers
  vs the values hardcoded in the reconstructor; per-layer GIFD lists one entry per searched layer),
  `victim-input-size`. Each prints `[gate] <claim> PASSED — <evidence>` into `main.log`; all pass on every
  committed config (all have `num_images: 1` and 13-entry BigGAN lists). Gates and resolvers are pure reads.
  **Proof: `golden: 10/10 identical` via the legacy shims (`captures/phase1/step4_legacy/`) and `10/10` via
  `run_attack.py` (`captures/phase1/step4_hydra/`).** Tests: 44 passed (T3 resolvers, T4 gates added). G8 (full-ResNet)
  logs the expected B08 warning: the patch prior still uses the name-rule value 8 on a victim without patches.

- **Phase-1 step 5 done (2026-11-26) — additive run records.** `src/pipeline/run_records.py`; `run()` now
  wraps the body (`_run()`) and writes, into the run root next to the unchanged legacy files:
  `legacy_config.yml` (byte copy of the `--config` actually consumed — for `run_attack.py` this is the
  flattened temp file, previously lost), `cli_args.json` (parsed argparse namespace), `config.yaml` +
  `config.txt` (Hydra entry only: resolved composed config; reproducing command + overrides),
  `target_selection.json` (attacked ids per epoch/experiment, rewritten after every selection) and
  `runtime_report.json` (in `finally`: status ok/error/interrupted, exception + traceback, wall time,
  `set_seed` and the **victim seed actually drawn** (`model_seed`, B32), git commit/dirty, torch/CUDA/cuDNN,
  device, determinism flags, thread count, env). Record writes are pure, atomic (tmp + rename) and never mask
  the run's own result. **Proof: `golden: 10/10 identical` via the legacy shims (`captures/phase1/step5_legacy/`) and `10/10` via `run_attack.py` (`captures/phase1/step5_hydra/`); every run root holds the new files (4 legacy, 6 Hydra), G10 records `status: error, UnboundLocalError` (B18) in `runtime_report.json`, GAN-free runs record `set_seed: null` with the drawn `model_seed`.** Tests: 51 passed (T6 run records added).

- **Phase-1 step 6 done (2026-11-26) — reconstructor split (P1-D2) + literals read from the artifacts.**
  The paper-path methods of `inversefed/reconstruction_algorithms.py` (2833 → 1357 lines) moved verbatim into
  `src/attack/{costs,priors,confidence,cross_modal,constants,closure,gifd,joint}.py` (mixins of GR / MJ; the
  old module re-exports every name), one module per commit (6a–6g). 6h: BigGAN latent size / class count from
  `G.config` (was 128 / 1000), BERT `[CLS]`/`[SEP]` from the tokenizer (was 101 / 102, B17); the generator
  gate checks positive ints instead of pinning 128 / 1000. T7 (frozen copy of the pre-split module +
  AST / binding-identity / functional tests). Method → module map with old line numbers (the `:NNNN`
  ledger evidence): `docs/PHASE1_REFACTOR_PLAN.md` §6.6. **Proof: `golden: 10/10 identical` on every commit 6a–6h via the legacy shims (`captures/phase1/step6{a..h}_legacy/`) and `10/10` via `run_attack.py` after 6g and 6h (`captures/phase1/step6g_hydra/`, `captures/phase1/step6h_hydra/`).** Tests: 296 passed.

- **Phase-1 step 7 done (2026-11-26) — clean config groups; Phase 1 complete.** The Hydra entry no longer
  reads a committed flat YAML: `configs/{paths,model,targets,attack}/` carry every value (legacy key names under
  `<group>.flat`, one owner group per key, enforced), generated from the floors; paper methods `attack=ig|ig_mmgia|
  gifd|gifd_mmgia|cwf|cwsf|cxgia|msgi`, per-dataset DCBA calibration from the paper in `targets.dcba`; run matrix
  in docs/EXPERIMENTS_v1.md §3. Golden presets rebased on the groups (T2 unchanged and passing). T8: the groups reproduce all 9
  floors in scope exactly (values and types); T9: paper presets match the paper / USAGE switches and share targets and
  components across methods (`image_norm` is the known exception → OWNER, strict xfail). IG budget is mandatory
  (`attack.budget.*`). Details and findings: `docs/PHASE1_REFACTOR_PLAN.md` §6.7. **Proof: `golden: 10/10 identical` via `run_attack.py` on the rebased presets (`captures/phase1/step7_hydra/`); the legacy shims read no Hydra config and their code is unchanged since step 6h (`captures/phase1/step6h_legacy/`). Tests: 369 passed, 1 strict xfail (`image_norm`, OWNER).**

### In progress
- Phase 2 (bug fixes from the ledger). Done: B35 (2026-12-03); B01 v2, B04, B05, B30, B32, B33, B36 (2026-12-04): the
  paper presets now run CLIP with a gradient on both modalities, one shared reconstruction per modality, seed 0 and
  deterministic GPU kernels (`configs/attack/phase2_defaults.yaml`); the golden presets pin the pre-fix behaviour
  (`src/attack/constants.LEGACY_PINS`). B02, B03 fixed 2026-12-04; B11, B10 fixed and B09 resolved (paper text) 2026-12-05. B12 fixed, B13 decided (keep pretrained, fix paper text), B07 / B39 / B06 fixed 2026-12-07.
  `image_norm` = 0 for every paper preset (owner 2026-12-07). Open before the paper reruns: IG budget (8000 used before,
  may change), CIFAR ids (docs/EXPERIMENTS_v1.md §1). B38 early stopping implemented 2026-12-08, on by default; defaults set after the step-3 logging run (text stops at its plateau, image runs its budget); step 4 done; owner option B: the GAN-path (CXGIA) text waits for the image search, GAN-free text stops at its plateau (−32 % wall on IG-type). Group 3 (2026-12-09): B14, B16 and the new B40 fixed (CSV writer for pandas 2, caption-only BLEU / ROUGE per result entry, per-restart text convergence on both joint paths); B41 (paper "near-perfect text" claim) raised for the owner. B37 decided: per-side λ, image 0.1 / text 0.01; B36: projection on.

- **prep_experiments** (`docs/prep_experiments.md`), Phase A (verification) done 2026-12-10:
  `docs/reviews/prep_phaseA_REPORT.md`. Fixed: B46 (explicit CLIP closure side), B52 (no patch prior on ResNet), B53
  (GradViT patch-prior form), V4 (true-gradient sha256 + norm per target in `target_selection.json`). New victim
  `model=resnet18_full_d6` (`mome_resnet18_full_depth6`: ResNet-18 image path + the d6 text path, random init).
  Owner decisions 2026-12-10:
  - K1 closed without more runs: CLIP on both modalities, λ image 0.1 / text 0.01 (B37, the §3.0 sweep's working
    level); the K1 trajectories (image pulled to the caption on IG+MMGIA; no LPIPS gain over GIFD at 10 % budget)
    are recorded in the Phase A report.
  - Patch prior: GradViT form, never on ResNet. TV kept as is. ResNet victim: random init.
  - Hardware: mixing GPU types is fine (V8 closed); record the GPU type per run.
  - N_EVAL = 20 per dataset. CENSOR is required in X16 (new module, D4). Primary cluster CYBERSERVER1; AWS secondary.

- prep_experiments Phase B (run infrastructure) built 2026-12-10 (CYBERSERVER1 steps now in `docs/CYBERSERVER1_RUNBOOK.md`): `docs/reviews/prep_phaseB_REPORT.md`. Envs
  (`env/`, `scripts/setup/setup_env.sh`), offline assets (`fetch_assets.sh`, `env.sh`), data + checksums
  (`fetch_data.sh`; B49 fixed: CIFAR root = `CENSOR_DATA_ROOT`), machine profiles (`configs/machines.yaml`,
  CYBERSERVER1 primary), experiment defs → manifests → runners → `result.json` → sync → registry → aggregate →
  Table VIII (`scripts/exp/`). S0 done on the laptop (15/15); CYBERSERVER1 half waits for the profile values + one
  owner run (report §3–4).

- prep_experiments Phase C (features) committed 2026-12-10 (995211d): `docs/reviews/prep_phaseC_REPORT.md`. F1
  trace (B50 fixed), F2 `clip_schedule`, F3 `img_match_weight`, F5 `attack.mult.*`, F6 `grp:` subsets + `msgi.py`,
  F7 `defence` dp_gauss / topk (+ `defence_calibrate.py`, d6 C calibrated), F8 DCBA removed (`cxgia` = `cwsf`), F9
  caption ids. CENSOR → backlog (B54). Golden numerically identical. CODE_VERSION `p2c-2026-12-10`. Prior-only cells
  decided (report §3: weight 0, constant λ, 1 restart).
- prep_experiments Phase D (runbook) written 2026-12-10, under review: `docs/reviews/prep_phaseD_REPORT.md`. New
  `EXPERIMENTS.md` (old plan → `docs/EXPERIMENTS_v1.md`), defs for every §5 experiment, `budget:` / `msgi:` / named
  target sets in the planner, `convergence.py` (X01), `msgi.py transfer` (X07), `ig_cxgia` preset; trace eval every 250
  steps in paper presets. 502 tests pass. **Dry plan: ≈ 8 400 laptop GPU-h at the full budget → X01 must cut ~10×.**
  Committed 2026-12-10 (3af7548).
- S0 rerun and R0 run on the laptop on 2026-12-11 (S0 15/15; R0 10/10, 3.15 GPU-h): `docs/reviews/prep_R0_REPORT.md`.
  R0 is a **no-go for ResNet**. The rd6 image gradient carries almost no image information (random init, BatchNorm in
  eval mode): unrelated images reach a gradient cosine of 0.964. Text attacks work. Owner 2026-12-11: **ResNet → backlog**.
  The ResNet halves of X05 / X05R / X06 are commented out (manifests: 60 / 8 / 40 jobs, d6 keys unchanged); X18 has
  `priority: backlog`. Tooling bug B55 is ledgered.
- Speed, 2026-12-11 (`docs/reviews/batched_restarts_FEASIBILITY.md`):
  - Batched restarts were checked and not built: the victim's forward cannot run under `torch.func` (`mome.py:817`),
    BigGAN gains only 1.46×, and batch 4 needs about 10 GB.
  - Instead, the **lean closure** (`fast_closure`, `src/attack/fast_match.py`; DEFAULT false, true in every paper
    preset): the same matching terms without the per-parameter loops, full-model gradients, per-step `topk` and
    `empty_cache`. Measured: CXGIA 1.73×, IG 2.27×, GIFD+MMGIA 1.53×, msgi 1.75×.
  - Tests: TL1–TL6 (`tests/attack/test_fast_closure.py`, equal to legacy within 1e-12 in float64; C_m / Q_m within
    1e-6, because legacy accumulates in float32). 545 tests pass. No golden rerun (key off in golden; owner).
  - The attack is chaotic: a 1e-7 change gives a different trajectory by step 3, and one target's LPIPS moves by about
    0.04. Only per-call and statistical equivalence are meaningful.
  - Full-budget plan now ≈ 4 400 laptop GPU-h (was ≈ 7 600). Committed 65dd395.
- speed_optimizations (`docs/speed_optimizations.md`), 2026-12-11, **not committed (for review)**:
  - Phase 1 (`docs/reviews/speed_optimizations_PHASE1.md`, harness `scripts/bench/bench_speed.py`): GPU busy
    17–20 %, the job is bound by Python and kernel launches. TF32, bf16, channels_last, compile, fused Adam and thread
    limits give nothing or are wrong. `deterministic: false` gives 1.25×, but it is not repeatable and needs 9.6 GB.
  - Phase 2 (`docs/reviews/speed_optimizations_PHASE2.md`): `cublas_workspace_pin: false` (1.15–1.19×, bit-identical)
    + `clip_cache` (exact CLIP reuse) + owner's `early_stop_gan_txt_plateau: true`.
  - Stack vs 65dd395, metrics identical on every bench: B-GAN 1.30×, B-GIFD 1.18×, B-IG 1.18×, B-PROBE ≈ 1.2×.
    CXGIA is now 0.157–0.174 s/step (0.37 this morning).
  - `CODE_VERSION p2s-2026-12-11`; manifests replanned; 554 tests pass. Plan ≈ 3 400 GPU-h (≈ 2 700 with 2 jobs).
  - **Found:** the GAN text plateau stop only fires in layers of ≥ `early_stop_window` (1 000) steps, so it did not
    fire at 2 600 steps.

- X01, 2026-12-12 (15/15 done, 38.7 GPU-h; `results/agg/X01_*`): best-of-4 restarts pays on the GAN path
  (0.02–0.08 LPIPS over the mean restart), not on IG (< 0.01); GAN curves are within 0.006 of their final LPIPS by
  7 800 steps and often rise late. **Owner calibration (applied):** `configs/budget/calibrated.yaml` = GAN
  `dcba.total` 8 000 (615 per layer), IG 8 000 / 8 000, 4 restarts everywhere; `early_stop_window` 500.
- BigGAN class choice, 2026-12-12 (owner: options 1 + 2; `src/attack/class_init.py`, tests
  `tests/attack/test_class_init.py`): the class was NOT random — `init_ys: optim` started every restart from the same
  near-uniform blend of the 1000 classes, optimised in layer 0 only, the leftover blend frozen into layers 1+. Now
  `ys_screen` (each restart starts from its best class by matching cost, distinct per restart) and `ys_tau_end` 0.1
  (one class frozen, not a blend); `ys_lr` available, 0 in presets. Report per run: `class_init_<target>.json`,
  `result.json` → `class_init`. `CODE_VERSION p2y-2026-12-12`. GPU check (`captures/prep/classinit`, CXGIA COCO 1003,
  1 300 steps, 2 restarts): legacy freezes a blend (top class 0.7 % / 1.0 % of the mass); new freezes one class (mass
  1.0); screening 47 s per restart (≈ 3 % of a calibrated job); LPIPS 0.587 → 0.525, PSNR 5.8 → 7.8 (one target,
  indicative only: chaos noise ≈ 0.04). **Owner 2026-12-12 (applied, all joint GIFD variants via phase2_defaults):**
  screening on, blend kept (`ys_tau_end` 1.0), own class lr `ys_lr` 0.1 — layer-0 check (`captures/prep/classinit/lr`,
  615 steps, 2 restarts): ≤ 0.1 keeps the screened classes and the blend, 0.3 / 1.0 abandon them for one-hot other
  classes; matching loss at 0.1 within noise of the best.
- X05 / X06, 2026-12-12 (laptop, 60 + 40 jobs, 0 failed, 2.68 + 1.84 GPU-h ≈ 154 s per job; `results/agg/X05_*`,
  `X06_*`): `msgi.py select` (rule, pooled over datasets) → `configs/msgi/selected_fedcola_d6.yaml` =
  **img `fedcola_img_block_img_emb`, txt `fedcola_txt_block_txt_emb`** (ranking `results/msgi_selection/fedcola_d6.json`).
  - Image, mean LPIPS-VGG over 3 datasets × 5 proxy ids: block+emb 0.801, emb 0.814, def 0.816, block 0.819. Gaps are
    small, but block+emb is best on every dataset and, per target, never beaten by def / block (0 / 15); emb beats it
    on 6 / 15. It is the paper's current default.
  - Text, mean steps to a perfect caption (budget 1 000): block+emb 152, block 153, def 201, emb never (BLEU 0).
  - Planned with the selection: X02, X13, X16P manifests; S0 replanned at `p2y` (cluster smoke test).
  - Calibrated-budget cost (`captures/prep/scripts/cal_cost.py`: X01 s/step × resolved steps × restarts; laptop, 2 jobs
    in parallel, GPU-h = sum of per-job walls ≈ 2 × wall): X05R 1, X07 5, X02 357, X13 304 (new keys), X09 112, X10 417,
    X16P 28, X16 821, X11 57, X08 53, X17 149 → **≈ 2 300 GPU-h ≈ 1 150 h wall on one 2-job GPU**. X02 is the
    critical path (X13 / X08 / X17 need its frozen schedule; X09 / X10 / X11 / X16 need X13).
- Laptop queue 1 + 2, 2026-12-12 (owner): S0 at `p2y` 15/15 (0.38 GPU-h; laptop speed reference for the A40), X05R 8/8
  (1.11 GPU-h), X07 120/120 (5.25 GPU-h), 0 failed. `msgi.py transfer`: Spearman proxy vs eval 1.0, probe vs converged
  0.8; selected = paper default = eval oracle (block+emb, eval LPIPS 0.829); paired vs def lower on all 3 datasets
  (p ≤ 0.037). MSGI (R1-M1) is closed for d6. Note: S0 GAN jobs now take 120–150 s (were 25–30 s at `p2s`): class
  screening costs ≈ 95 s per restart with 2 jobs on the GPU (47 s measured alone) → ≈ 6 min per calibrated GAN job
  (4 restarts), ≈ 5 %.

- Servers made ready, 2026-12-14 (owner: run on CYBERSERVER1 and an AWS g6.12xlarge). No attack code changed,
  `CODE_VERSION` unchanged. Rehearsed on the laptop: the full bootstrap in an empty home without a GPU, and the generated
  Slurm script on S0 with a kill -9 and a resubmit (`captures/prep/cluster_sim/`). Not tested: the real cluster, the real
  AWS machine, torch cu126 on a GPU (the laptop's sm_120 cannot run it).
  - **Fixed, would have broken the first day:** the cluster env install replaced torch 2.9.1+cu126 by the newest torch (the
    laptop's `nvidia-*-cu12` 12.8 pins in `requirements-common.txt`); `run_local.py` put every job on GPU 0;
    `make_slurm.py` made one array element per 2 jobs (QoS job limit 10) and a second call overwrote the keys file of a
    running array; a killed job stayed "running" for 24 h; `sync_back.sh --exp` failed while some jobs had not started;
    `fetch_assets.sh` left out the CLIP weights on a fresh machine (it now also checks the laptop's model revisions).
  - **New:** `bootstrap.sh` (one command per machine), queue files, worker mode (long Slurm tasks that take job after job),
    one GPU per job slot, atomic claims, `status.py --detail`, `STOP` file, `pack_curve.sh`, profile `aws_g6_12x`.
- X16P on the laptop, 2026-12-15: 14/14 in 13.2 h, 0 failed, one job at a time (≈ 55 min each). Two real GAN jobs
  filled the 12 GB card and gave ≈ 3.8 steps/s together vs ≈ 5.9 alone, so the `laptop` profile is now 1 job per GPU
  (pack_curve ran with screening off, ≈ 3 GB a job; a real job holds ≈ 6.7 GB). LPIPS-VGG, 2 COCO proxy ids: none 0.486,
  dp 1e-5 / 1e-4 / 1e-3 0.510 / 0.511 / 0.553, top-k 10 / 1 / 0.1 % 0.509 / 0.569 / 0.648; IG without a prior ≈ 0.80.
  Far from broken, so the owner added dp 1e-2 / 1e-1 and top-k 0.01 % (6 jobs; the first 14 keys unchanged).
  Those (same evening, 6/6, 0 failed): dp 1e-2 / 1e-1 0.739 / 0.783, top-k 0.01 % 0.722 (PSNR 7.7, the lowest).
  **Owner 2026-12-15: X16 levels dp z 1e-3 / 1e-2 / 1e-1, top-k 1 / 0.1 / 0.01 %** (X16.yaml; planned with phase 2).
- Results route, 2026-12-15 (owner): only the school laptop reaches alpha / beta / gamma, and it runs PowerShell only.
  `scripts/exp/fetch_results.ps1` there (ssh + scp: export_results.py on each machine, archive to Downloads), archives
  carried to this laptop, `import_results.py <folder> --aggregate X..` here. alpha / beta / gamma: `ssh_host: none`.

- X14 / X15 built, 2026-12-16 (owner: B = 4 / 8; attacks IG, IG+MMGIA, GIFD, CXGIA; COCO + Flickr; partial = 1 epoch,
  converged = validation plateau; contrastive stand-in trainer; training data downloaded on the machine; run after the
  mandatory experiments). F10 batch path (B22 above): `src/attack/closure.py` (per-pair CLIP), `class_init.py` (class
  rows, batch screening), `gates.py`, `src/pipeline/batch_match.py`, result.json `batch`. F11: `src/models/victim_state.py`
  (flat key `victim_state`, loaded before the true gradient, sha256 in result.json `victim`),
  `scripts/train/train_victim.py`, `scripts/fetch_train_data.py`. No new key in a planned job: `plan.py --check all`
  = every manifest at the current CODE_VERSION unchanged (R0 / X01 are historic, p2s); CODE_VERSION unchanged.
  Checks: tests/attack/test_batch.py; full suite 579 passed, 17 skipped. GPU (`captures/x14_check/`): the 5 S0 COCO
  jobs rerun at B = 1 with the new code: metrics and true-gradient sha256 IDENTICAL to the earlier laptop results;
  each X14 attack at B = 4 (S0 tiny budgets, 2 restarts) ran end to end with GT matching and per-image metrics
  (wall 40 / 62 / 221 / 223 s for ig / ig_mmgia / gifd / cxgia, peak 1.9–4.7 GB; screening gave 8 distinct classes);
  trainer smoke + overfit (train loss 4.16 -> 0.38 on 448 pairs, plateau rule picked epoch 3); an IG run on a trained
  checkpoint (loaded before the true gradient, sha256 recorded, gradient differs from the untrained one).
  Pairing decision (mine, documented): pairs are matched to the ground truth as a whole by image LPIPS (the victim's
  per-pair loss keeps image j with caption j). Screening at B > 1 scores a class with the whole batch from it.

### Next tasks (ordered)
1. Phase 2 = ALL remaining work on alpha / beta / gamma (owner 2026-12-18; laptop runs nothing; 2 jobs at a time):
   `alpha_p2` / `beta_p2` / `gamma_p2`, runbook §7 (alpha / beta first train X15's stand-in victim); 1 471 jobs, ≈ 14
   days, ≈ $980 (EXPERIMENTS.md §0.2). Owner scope cuts if time gets short (X16 at 2 levels first).
2. B55 fixed 2026-12-18 (X11 can be aggregated). X04 trajectory figure from the X02 traces (0 GPU).
3. Paper: CXGIA ≈ GIFD on images in X02 (no significant LPIPS gap); the claims at `docs/main.tex:52, 165, 947` need
   the X13 n = 20 numbers and the text-side change (B37, B41).
4. Phase 2 report: one fix per ledger item, each with its expected numeric effect and a golden re-baseline plan;
   owner decisions first (B01, B04, B05, B11, B13, B32 seed 123, B33, image_norm sharing, IG budget, CIFAR target ids).

### Backlog (owner 2026-12-10)
- **CYBERSERVER1 on hold** (owner 2026-12-15: continuously faulty; follow up in a new thread). Its queue moved to
  `alpha`.
  - Works: the Slurm account is `student` (must be named with `--account`); the partition allows all accounts; `nvidia-smi`
    exits 0 on cyberserver1 (A40) and cyberstation2 (RTX 4090); the home folder with the clone is there and passes a
    write check on both nodes (jobs 10149, 10150, started with `--chdir=/tmp`). cyberstation1 was down.
  - Seen: no `--mem` → pending for ever (`QOSMaxMemoryPerUser`); `srun` ran on cyberstation2 but printed nothing; job
    10146 ended with 0:53 (its command and the cause are not known).
  - Changed for it, **never run anywhere, tests included** (e4c7e88): jobs start in `/tmp` and open their log themselves,
    `gpu_run.sh` replaces `srun`. Result on the cluster not reported.
  - Resume: 1. the end of `~/bootstrap.log` and `~/cluster_checks.txt`; 2. `git pull`, `bash scripts/setup/gpu_run.sh
    nvidia-smi`; 3. `sacct -X -u $USER -S now-1day --format=JobID,JobName%20,State,ExitCode,NodeList%30`; 4. bootstrap
    again, S0. Open owner decisions: A40 only (`nodelist`), `hig_gpu` (2 GPUs).
- If time: ~100 targets for 2–3 main baseline results (X13 subset), on top of N_EVAL = 20.
- **ResNet victim** (owner 2026-12-11; R0 no-go, `docs/reviews/prep_R0_REPORT.md`): the ResNet halves of X05 /
  X05R / X06 and all of X18 (Table VI, "ResNet victim"). To re-enable:
  1. Fix the victim's image-gradient information first. Options: MSGI with the early / mid subsets (a GIFD check costs
     about 0.75 GPU-h), or a pretrained image path (reverses the 2026-12-10 random-init decision).
  2. Then uncomment the `rd6` lines in the defs and replan.
- **Batched restarts** (`docs/batched_restarts.md`; owner 2026-12-11: backlog after the feasibility check). Re-profile
  with the lean closure first; reconsider only if the GPU is still mostly idle. It needs a `torch.func`-safe adapter for
  `FedCola/src/models/mome.py:817` (a Parameter assigned in `forward`; E6 forbids editing the model) and about 10 GB at
  batch 4 (24 GB machines).
- OWNER check: CYBERSERVER1 compute nodes have internet (assumed; `fetch_assets.sh` still makes runs offline-safe).
- CENSOR in X16 (owner 2026-12-10: backlog; X16 runs the easy defences only). Adaptation, when picked up: a new
  `censor` level in `src/defences/` (not `defense.py`, D4); per-layer orthogonal random direction with the true
  layer norm; score the candidates with the FedCola pair loss after one local step; ALWAYS release the best of
  `our_num_tries` (10); non-adaptive like the others (observed gradient only). See ledger B54.

### Commands that work now
- prep Phase C: `python scripts/exp/msgi.py candidates --model <preset>` / `msgi.py select --model <preset> --img-exp
  X05 --txt-exp X06`; `python scripts/exp/defence_calibrate.py --machine laptop --model fedcola_d6 --targets coco_mm
  flickr30k_mm cifar100_mm`; run keys: `attack.flat.clip_schedule=…`, `attack.flat.img_match_weight=0`,
  `attack.mult.<clip|patch|tv|alpha|tau|theta_on>=f`, `attack.flat.defence=dp_gauss|topk
  attack.flat.defence_strength=…`, `attack.flat.img_indices=grp:<group>+…`, `attack.flat.trace_eval_every=N`.
- Experiments (prep Phase B): `python scripts/exp/plan.py --exp S0` → `run_local.py --exp S0 --machine laptop
  --parallel 2` (or `make_slurm.py … && sbatch slurm/<XID>_<machine>.sbatch`) → `status.py --exp S0 --machine
  laptop` → `bash scripts/exp/sync_back.sh laptop --exp S0` → `aggregate.py --exp S0` → `tables.py --table VIII
  --exp S0`. Setup per machine: `scripts/setup/{setup_env,fetch_assets,fetch_data}.sh`; before a manual run:
  `export CENSOR_ASSETS=…; source scripts/setup/env.sh`.
- Cluster ↔ personal laptop (no ssh route; owner 2026-12-10): on the cluster `python scripts/exp/export_results.py
  --machine cyberserver1 [--exp X]` → school laptop PowerShell `scp <you>@cyberserver1head.csit.local:censor_export/<archive>
  $HOME\Downloads\` → personal laptop `python scripts/exp/import_results.py <archive>`. Quick look on the cluster:
  `collect.py --local cyberserver1` + `aggregate.py --exp X --registry results/registry_cyberserver1.csv --out-dir results/agg_local`.
- `python -m pytest tests -q` → 438 passed, 16 skipped (prep Phase A `tests/attack/test_phase_a.py`; the 2 new skips are `invert_biggan`, changed on purpose for B46; T1 DCBA, T2 adapter equality, T3/T4 resolvers +
  gates, T5 adapter/validate, T6 run records, T7 reconstructor split — the 14 skips are the methods Phase 2 changes on
  purpose, T8 floors, T9 paper presets, golden tooling, B01 `tests/attack/test_clip_grad.py`, B11/B10 `tests/attack/test_reachable.py`, B12 `tests/attack/test_image_norm.py`, B38 `tests/attack/test_early_stop.py`, B14 / B16 `tests/pipeline/test_save_to_table.py` / `test_text_metrics.py`, B40 `tests/attack/test_text_convergence.py`).
- `grep -h '\[gate\]\|\[resolve\]' <run_dir>/main.log` → one line per gate / resolved value for that run.
- `python scripts/run_attack.py experiment=golden_G1 +override.output_dir=/tmp/x` → runs G1 through the
  Hydra entry; `python run_joint_mm_rec.py --config <yml> <flags>` → unchanged legacy CLI via the shim.
- `python scripts/capture_golden.py --out <dir> --via run_attack` → captures the golden set through the Hydra
  entry; verify with `scripts/verify_refactor_equivalence.py golden <dir>`.
- `python scripts/capture_golden.py --out <dir>` then `python scripts/verify_refactor_equivalence.py golden <dir>`
  → `RESULT: IDENTICAL (10/10 runs)` on unchanged code (≈ 7 min on CPU).

### Config/schema changes
- 2026-12-18 (owner, B37 / X02): flat key `clip_txt_gate` (none | conf; DEFAULT_CONFIG none), set only in
  `configs/attack/cxgia.yaml` / `ig_cxgia.yaml` with `clip_lambda_txt: 0.001`. X02 / X01 / X16P cells name `attack=cwsf`
  (the pre-change cxgia: same keys, `plan.py --check` OK); the cxgia cells of every later def are new keys.
- Added (new, parallel to the untouched flat YAMLs): `configs/` Hydra tree; `dcba: {mode, total,
  peak_layer, sigma}` (in `attack.flat` or `override`) as the single source of truth for GIFD `steps`;
  `override._add_<key>` to add a key on purpose.
- Step 7: the Hydra entry composes `paths/ model/ targets/ attack/` groups (legacy key names under `<group>.flat`,
  one owner group per key and per FedCola flag); `legacy_base` removed from the Hydra path (flat YAMLs still run
  through the shims); `attack.variant` replaces `_meta.variant`; `attack.budget.*` holds owner-mandatory budgets;
  `targets.dcba` the per-dataset DCBA calibration; env roots `CENSOR_DATA_ROOT`, `CENSOR_OUTPUT_ROOT`.

### Phase-2 bug ledger

Detail and evidence for every row: `docs/PHASE0_SURVEY.md` §8. Bare `:NNNN` evidence = line in `inversefed/reconstruction_algorithms.py` at
tag `tdsc-before-refactor-v1`; after step 6 most of that code lives in `src/attack/*` (map: `docs/PHASE1_REFACTOR_PLAN.md` §6.6). Status: `open` = not fixed (Phase 2);
`owner` = needs an owner decision before a fix is designed.

| id | sev | symptom | evidence | affects | status |
|---|---|---|---|---|---|
| B01 | H | CLIP term passes no gradient to image/text; acts only via fusion weights / λ(t) | `reconstruction_algorithms.py:1784-1806,1884-1902`; probe | all +CLIP / MMGIA / CWSF rows | fixed 2026-12-04 (v2): flat key `CLIP_grad_mode` = `full` (default; every paper preset): the image-subset closure differentiates CLIP(image) through a torch copy of CLIP's preprocessing, the text-subset closure differentiates CLIP(text) through a straight-through soft-token surrogate (forward = exact CLIP embedding of the decoded caption; gradient via softmax(cos(dummy, victim vocab)/τ) mapped to CLIP token embeddings; `CLIP_text_tau` `auto` = 1/√d); w_m and λ(t) detached. `image` = image-only ablation; `legacy` = pre-fix, numerically unchanged (golden). λ₀ per side (B37): `attack.clip_lambda_img` (default 0.1, the term weight) and `attack.clip_lambda_txt` (default 0.01, flat `CLIP_lambda_txt`; `same` = legacy shared λ). Probe `captures/phase2/b01_probe_v2` (COCO, λ 0.1): image cos(CLIP grad, CLIP-alignment direction) +0.98…+1.00; text receives a CLIP gradient (≈2 % of its matching gradient). Code: `src/attack/{cross_modal,closure,constants}.py`. Tests: `tests/attack/test_clip_grad.py` |
| B02 | H | COCO/Flickr victim input normalised 0.5/0.5, attack uses ImageNet stats | `data_processing.py:171`, `consts.py:45-61` | COCO/Flickr image numbers | fixed 2026-12-04: flat key `norm_from_victim` (default true, every paper preset) — the run loop reads `dm, ds` from the `Normalize` inside the target dataset's own transform (`src/pipeline/image_space.py:victim_norm_stats`, logged as `[resolve] image norm ...`); CIFAR stats are unchanged (transform = consts). Check `captures/phase2/b0203_tiny` (COCO, tiny GIFD): resolves 0.5/0.5 from `CocoCaptionsCap.transform`; saved GT PNG now spans 0.00–0.93 (std 0.28) vs 0.18–0.68 (std 0.14) with the old stats — the old COCO/Flickr PNGs and PSNR were in a contrast-compressed space. Pin `norm_from_victim: false` (LEGACY_PINS, golden presets). Tests `tests/pipeline/test_image_space.py` |
| B03 | H | SSIM/LPIPS on normalised tensors, PSNR on `[0,1]` | `run_joint_mm_rec.py:696-701` | SSIM/LPIPS columns | fixed 2026-12-04: flat key `metrics_pixel_space` (default true) — MSE, PSNR, SSIM, LPIPS all on the de-normalised `[0,1]` images, LPIPS with `normalize=True` (`src/pipeline/image_space.py:image_metrics`). Same reconstruction, metrics only (`b0203_tiny/new` vs `legacy_metrics`): SSIM 0.060 → 0.088; LPIPS unchanged on COCO/Flickr (after B02 their normalised tensor is exactly `2x−1`, LPIPS's own input), changes on CIFAR. Old SSIM / LPIPS cannot be recomputed from old COCO/Flickr PNGs (B02: saved in the compressed space). Pin `metrics_pixel_space: false` |
| B04 | M | text-side CLIP term uses the random dummy image, not the GAN image | `:2071-2073,2139` | text R_cross | fixed 2026-12-04: `joint_shared_recon: true` (default) — the GAN path's text closure matches against the current GAN image (detached) and the text optimiser owns only the caption (no `img_for_text_opt` copy), so `confidence_img` and the CLIP image target on the text side come from the reconstruction; `false` = pre-fix (`src/attack/joint.py`) |
| B05 | M | GAN-free joint: both optimisers own both modalities | `:2397-2398` | IG / MMGIA rows | fixed 2026-12-04: same switch — the GAN-free joint path gives each Adam optimiser only its own modality and each closure reads the other modality detached; `false` = pre-fix (both optimisers own both) |
| B06 | M→L | `img_lr` dead in GAN path (lr from `lr_io` schedule) | `:2085,2107-2109` (now `src/attack/joint.py`, `invert_biggan`: Adam built with `img_lr`, lr overwritten before the first step) | reporting | fixed 2026-12-07 (no numeric change): one `[B06]` log line per run states the image lr is `lr_io[layer]` + `get_lr` and that `img_lr` is unused there; USAGE parameter table notes it (`img_lr` stays live on the GAN-free path) |
| B07 | M→L | DCBA text budget uses `index*steps`, not cumulative | `:2041,2138,…` (now `src/attack/joint.py`, `invert_biggan`) | runs with txt budget < Σsteps | fixed 2026-12-07: the text step count is the sum of the earlier layers' steps (`txt_done`), used for the budget check, `text_recon_completed` and the intermediate-text log; the check is now `<` (exactly `txt_max_iterations` text steps; legacy `>=` allowed one more). No pin: identical whenever the steps are uniform (every golden GAN run: `[2]*13`) and whenever the text budget does not bind (paper presets: 30000 > Σsteps 13000; legacy max `index*steps` ≈ 9.7k). Only the intermediate-text log iteration numbers change on gaussian DCBA. Check: `captures/phase2/b39_check` (text counter 0…12 over steps `[0,0,0,0,1,1,1,1,1,2,2,2,2]`). Note: on the GAN path the text never gets more than Σ image steps, whatever its budget |
| B08 | M | patch size by name substring; resnet18 → 8 | `run_joint_mm_rec.py:193-201` (now `src/models/resolve.py`) | ResNet runs | open — Phase-1 resolver reads ViT patch size; ResNet keeps legacy value + WARNING. Since B52 (2026-12-10) the value is unused on ResNet (patch prior off) |
| B09 | L | confidence ε differs from paper: Eq. conf-weight (`docs/main.tex:548-559`) adds ε to the denominator; the code (`src/attack/confidence.py:66-73`) returns C_m = 0 when either gradient norm is < 1e-10 and clamps to [0, 1] (the upper clamp is a no-op for a cosine; the lower one is the paper's max(0, ·)) | `src/attack/confidence.py:66-73` vs `main.tex:548-559` | doc only; numerically the same unless a norm is ~0 | resolved 2026-12-05 as a paper-text fix, no code change (the golden set depends on this code). Proposed wording for `main.tex` (owner edits the paper): drop "+ ε" from Eq. conf-weight and replace "(where ε is a small numerical stability constant)" with "(C_m is set to 0 when either gradient norm is below 10⁻¹⁰)" |
| B10 | M | schedule mode silently falls back to average: an unknown `CLIP_confidence_schedule` (incl. `true`) ran `global_avg`, an unknown `CLIP_conf_shed_decay` ran `exponential`, and the convergence log always printed the average confidence, not the value the schedule used | `src/attack/closure.py` (schedule block) | CWSF / CXGIA if a mode string is mistyped; the logs | fixed 2026-12-05: allowed values in `src/attack/constants.py` (`CLIP_CONF_SCHEDULES`, `CLIP_CONF_DECAYS`); refused at startup (`src/config/validate.py`) and in the closure (ValueError, no fallback); the log line prints the C the schedule used plus C_img / C_txt. Every committed config uses `false` / `global_min` / `exponential`, so no run changes. Tests: `tests/attack/test_reachable.py` T-B10a |
| B11 | M→L | word-embedding gradient unmatched by dummy; `C_txt` < 1 always: the true gradient (token ids) has a block for BERT's 30522×384 word table, the dummy (`inputs_embeds`) never reaches it (grad None → zeros), yet the text sets kept it, so even the perfect caption scored C_txt, Q_txt, text cosine < 1 | probe V5; `src/attack/closure.py` | CWSF / CXGIA λ(t), MMGIA Q weights, MSGI text rows, early stopping on C_txt (B38) | fixed 2026-12-05: `reachable_target` zeroes the target on every parameter the dummy cannot reach (auto-detected, `grad is None`) for matching, C_m, Q_m and `_score_trial`; flat key `match_reachable_only` (default true; legacy pin false). **Measured size is small** (`docs/B11_UNREACHABLE_GRADIENT.md` §3): the word block is ≈ 0.02 % of ‖text grad‖² (cap 0.9999; COCO / Flickr / CIFAR d6, COCO d12 0.01 %); in a COCO CXGIA run min(C_img, C_txt) was the image in 100 % of steps, so λ(t) was never affected. Matters for C_txt-based early stopping and other victims. Tests: `tests/attack/test_reachable.py` |
| B12 | M→L | `image_norm` divisor 32² vs 224² by dataset key: the unimodal `CIFAR100` client feeds 224×224 images (golden G7 `main.log`: input (3, 224, 224)) but was divided by 32², so its term was 49× the `CIFAR100_MM` one; a dataset missing from `imsize_dict` raised KeyError | `:1510,1514` (now `src/attack/closure.py`) | unimodal vs MM CIFAR | fixed 2026-12-07: `image_area` divides `image_norm` / `group_lazy` by the H·W of the image actually optimised (any dataset / size); flat key `image_norm_from_input` (default true; legacy pin false); one `[B12]` log line per run. **Measured size negligible** (`captures/phase2/b12_effect`): with weight 1e-6 the term is ≈ 4e-7 (old) / 8e-9 (fixed) vs a matching loss of 0.15–0.3; only GIFD-type runs have it — the GAN-free (IG) path forces `image_norm = -1` (`src/attack/joint.py:85`, `inversefed/reconstruction_algorithms.py:490`, `geiping`). **Owner 2026-12-07: `image_norm: 0` for every paper preset** (`configs/attack/phase2_defaults.yaml`; floors / golden keep 1e-6 GIFD-type); asserted by T9 (no longer xfail). Tests: `tests/attack/test_image_norm.py` |
| B13 | M | image path ImageNet-pretrained; paper says untrained | `mome.py:1063-1091`; `configs/model/fedcola_d{6,12}.yaml` (`--pretrained: true`) vs `main.tex:935` ("untrained network") | paper text | **owner 2026-12-07: keep the pretrained victim, correct the paper** (l.935). No code / config change. **For the review (related work + experiments):** the paper attributes the inflated MSGI image SSIM to embedding-layer gradients (`main.tex:977`); with a pretrained image embedding this may come from the pretraining, so add an MSGI study with a **randomly initialised embedding layer** (patch and ResNet embeddings; the pending section at `main.tex:1419` already lists "Pretrained vs rand init embeddings"). Tracked in docs/EXPERIMENTS_v1.md §7 |
| B14 | M | `save_to_table` **crashes on pandas ≥ 2** at the first table (`DataFrame.append` was removed in 2.0; the catch-all `except` branch appends too — the survey's "silently overwrites" was wrong), and its catch-all `except` silently replaced a table it could not read (rows lost) | `inversefed/utils.py:43-56` (pre-fix); measured 2026-12-09 on pandas 1.5.3: an empty existing table was silently replaced | every CSV; a fresh env with current pandas | **fixed 2026-12-09** (Group 3): `_append_row` = pandas-1 `append` rebuilt on `concat` (byte-identical on 1.5.3, including the `target_id` 10 → 10.0 quirk of all-numeric rows, kept by owner decision); a new table only when the file is missing; an unreadable table is moved to `<file>.corrupt-<time>` with a `[B14]` warning. Tests `tests/pipeline/test_save_to_table.py` (byte identity vs the pre-fix code, `append` removed). Note: `env.yml` (Python 3.8, torch 2.0, pandas 1.4.3) does not describe the env in use (Python 3.10, torch 2.11 nightly cu128, pandas 1.5.3); the AWS setup needs its own spec. Checks: golden `captures/phase2/g3_golden` vs `b38v3_golden` identical in every loss, score, result, init, RNG, model, true gradient and metric table incl. `table_Metrics_Text.csv` (only the two new pin keys in config / config_m / table_configs.csv and the output path differ; G10 = B18 crash); GPU `captures/phase2/g3_check`: IG+MMGIA (COCO id 10, step-3 budget, oracle stop) length 126 / exact 232 per step vs the legacy 150 / 250 every 50, BLEU / ROUGE 1.0 on the exact caption; CXGIA toy (260 steps, 2 restarts): GAN-path record, reported restart 1 (exact at 195) while restart 0 was exact at 111, per-entry columns for all 27 entries |
| B15 | L | inline comments in `.gitignore` | `.gitignore:2-3` | hygiene | open |
| B16 | M | **BLEU / ROUGE scored the raw strings**: [CLS] / [SEP] / 8× [PAD] on both sides plus the reconstruction's text after its first [SEP]; only the last result entry was scored (no text metrics for `es_converged` or per layer); the scorers were fetched from the hub once per target | `src/pipeline/attack_run.py:866-925` (was `run_joint_mm_rec.py:738-794`); measured 2026-12-09: the exact COCO caption of `captures/phase2/b38_cmp/ig_mmgia` scored BLEU 0.348 / ROUGE-L 0.615 raw, 1.000 / 1.000 on the captions | `table_Metrics_Text.csv` (the paper has no BLEU / ROUGE table: l.945 is commented out) | **fixed 2026-12-09** (Group 3): `text_metrics: clean` (default; legacy pin `legacy`) scores the caption only (tokens between the first [CLS] and the first [SEP], special tokens from the tokenizer dropped, `src/pipeline/text_metrics.py`) and adds `<entry>_bleu`, `<entry>_rouge1`, `_rouge2`, `_rougeL`, `_rougeLsum` for every result entry; the unprefixed columns stay = the last (reported, B27) entry; scorers loaded once per process; an empty caption scores BLEU 0 (evaluate's BLEU raised ZeroDivisionError). `num_images > 1` stays gated (B22). Tests `tests/pipeline/test_text_metrics.py`. Checks: golden `captures/phase2/g3_golden` vs `b38v3_golden` identical in every loss, score, result, init, RNG, model, true gradient and metric table incl. `table_Metrics_Text.csv` (only the two new pin keys in config / config_m / table_configs.csv and the output path differ; G10 = B18 crash); GPU `captures/phase2/g3_check`: IG+MMGIA (COCO id 10, step-3 budget, oracle stop) length 126 / exact 232 per step vs the legacy 150 / 250 every 50, BLEU / ROUGE 1.0 on the exact caption; CXGIA toy (260 steps, 2 restarts): GAN-path record, reported restart 1 (exact at 195) while restart 0 was exact at 111, per-entry columns for all 27 entries |
| B17 | L | BERT ids 101/102 hardcoded | `text_utils.py` | tokenizer change | **done (Phase 1 step 6h)**: ids from `tokenizer.cls_token_id` / `sep_token_id`; equal for bert-base-uncased |
| B18 | L | `UnboundLocalError init_txt` → text / GAN-free IMG_TXT via `run_mm_rec.py` crash | `:1004,1042` | text-client runs | open |
| B19 | L | `FedAvgReconstructor` super() args wrong | `:2528` | legacy | open (untouched) |
| B20 | L | StyleGAN2 paths broken | `:661-668,2234,2309` | legacy | open (untouched) |
| B21 | L | `bn_stat` loop shadows `i` | `:1505` | latent | open |
| B22 | L | `num_images>1` silently wrong in CLIP/ys paths | B22 sites | batch > 1 | gated (`batch-size-1`, step 4); **batch path built 2026-12-16 (F10, X14)** on the joint multimodal path only: per-pair CLIP terms, one BigGAN class row per image, GT matching by image LPIPS (`src/pipeline/batch_match.py`); every other path still gated (`batch_unsupported`) |
| B23 | L | `torch.manual_seed(123)` at import of `defense.py` | `defense.py:23` | reproducibility | open |
| B24 | M | `txt_shape` hardcoded `(10 or 20, 384)` | `run_joint_mm_rec.py:597-600` (now `src/models/resolve.py`) | new datasets/victims | Phase 1 done: `(seq_len, embed_dim)` from the victim; on mismatch legacy kept + WARNING — make it a hard gate in Phase 2 |
| B25 | L | `Bimagenet_io_mean` typo | `consts.py:39` | legacy | open (untouched) |
| B26 | M | `num_classes = 25499` for every FedCola victim | `inversefed/nn/models.py:171` | unimodal client rows | open |
| B27 | M | which result row is reported was undefined | `table_Metrics.csv` | tables | **decided: `Best_first_*`** |
| B28 | L | config mutated at runtime; saved ≠ effective | `:51-137,525-565` | provenance | open |
| B29 | L | YAML `None` is the string `'None'`, not null | configs | defence switch | open |
| B30 | L | Flickr unimodal label map iterates `set(str)` → depends on `PYTHONHASHSEED` | `flickr30k.py` (`list(set(self.images))`) | Flickr img/txt client labels | fixed 2026-12-04: `sorted(set(...))` (`FedCola/src/datasets/flickr30k.py:36`); changes the Flickr unimodal label ids (they were random per process before) |
| B31 | M | committed unimodal / text / older-MM YAMLs lack keys `run_mm_rec.py` reads → `KeyError` (`CLIP_loss`, `patch_prior`, `skip_model_training`, `init_ys`, …): `run-cifar100-img.sh`, `run-cifar100-gen-img.sh` (after the attack), `run-mm-txt.sh` crash today | golden G6/G7/G10 first capture | unimodal-client results cannot be regenerated from the repo | open |
| B32 | H | GAN-free configs have empty `set_seed:` → `construct_model` draws the victim seed from the **unseeded** global numpy RNG: every IG / MMGIA run attacks a differently initialised victim (random text path), unlike GAN-based runs (seed 123); baselines are not reproducible and not paired with GIFD/CXGIA | `inversefed/nn/models.py:22-29`; `configs_gan_free_*`, `configs_joint_fedcola_*` (`set_seed:` empty); first golden noise-floor check: G3 victim weights differed between two runs | fairness of every GAN-free vs GAN-based comparison; reproducibility of IG / MMGIA rows (the CSV `seed` column records which victim each old run used) | fixed 2026-12-04 (owner: default seed 0): every paper preset sets `set_seed: 0` (`configs/attack/phase2_defaults.yaml`); `base_*` floors / golden presets keep the committed values. FedCola `--seed` is never read on the attack path (grep) |
| B33 | M | GPU runs are not deterministic: the run loop sets `torch.backends.cudnn.benchmark = inversefed.consts.BENCHMARK` (`True`) at import, and `inversefed.utils.set_deterministic()` (benchmark off, cudnn deterministic) is defined but never called on the paper path; `runtime_report.json` records `cudnn_benchmark: true` | `inversefed/consts.py:5`, `src/pipeline/attack_run.py:44`, `inversefed/utils.py:70-73` (no caller); found in step 5 | repeatability of GPU runs (AWS L4); golden captures are CPU and unaffected | fixed 2026-12-04: flat key `deterministic` (default true, `src/pipeline/attack_run.py:_apply_determinism`): cudnn.benchmark off, cudnn.deterministic, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `use_deterministic_algorithms(True, warn_only=True)`, math-only SDPA (the flash / memory-efficient attention backward is non-deterministic), and GIFD's 256→224 area resize as two averaging-matrix products on CUDA (`src/attack/resize.py`; `adaptive_avg_pool2d` CUDA backward has no deterministic kernel). First repeat check failed (all 104 outputs differed, `captures/phase2/b01_sweep/lam0.1{,_repeat}`); after the attention + resize fix two CXGIA runs are byte-identical (`captures/phase2/b33_detcheck`: table_Metrics identical, 52/52 reconstructions identical) |
| B35 | L | recorded sample ids wrong: `target_id = target_id_` ran inside the per-layer results loop, so every per-layer table after the first recorded the *next* index (`id + 1` for `num_images=1`); the batched selection logged `next - 1` (wrong ids, `target_selection.json` and `{tid}_gen.png` names when `target_id_increment != 1`); `Metrics` used `target_id - 1` | `src/pipeline/attack_run.py` (before fix :521-535, :823-828); legacy `run_rec.py:267-280,440-455` has the same code (D4, unchanged); found 2026-12-03 in a CIFAR smoke run | joining per-layer tables by `target_id`; old run dirs: trust `table_Metrics*.csv` / `*_gen.png` names (right for `num_images=1`), not per-layer `target_id` | fixed 2026-12-03: all tables record `tid_list[0]`, the batched path records the index it read |
| B36 | L | the run loop hands the reconstructor a hand-written key whitelist (`config_m`, three branches), not the flat config: a new / unlisted key is dropped silently and `_validate_config` backfills the default. The `mm` branches (`optim: GAN_based` / `GAN_free`) do not pass `CLIP_fused_loss`, `CLIP_confidence_*`, so fusion is silently off there (no committed `mm` YAML sets them > 0 today) | `src/pipeline/attack_run.py:317-476`; found 2026-12-04 when `CLIP_grad_mode` first did not reach the reconstructor (probe recorded `legacy`) | any new reconstructor key; `mm` runs with CLIP fusion | fixed 2026-12-04: after the whitelist, every `DEFAULT_CONFIG` key the flat config sets is passed through (the whitelist's own values win). **Behaviour change found by the golden check:** every committed floor sets `project: true` (GIFD/ILO spherical projection of z at layer 0), which the whitelist dropped — every pre-fix GIFD-type run (all paper GIFD / CXGIA rows) ran WITHOUT the projection; Phase 2 runs with it. `project: false` is in `LEGACY_PINS`. **Owner 2026-12-04: projection ON** for every GIFD-type run (basic GIFD behaviour); asserted by T9 (`tests/config/test_paper_presets.py`) |
| B37 | H | **CLIP with a real gradient lets image and caption co-adapt to fool CLIP** (method finding, not a code bug): with `CLIP_grad_mode: full`, raising λ raises CLIP sim(reconstructed image, reconstructed caption) while both drift from the ground truth — CXGIA COCO (2 targets, 1 restart): text token-F1 0.95 (GIFD, no CLIP) → 0.85 / 0.56 / 0.49 / 0.31 at λ 0.01 / 0.1 / 0.3 / 1.0; CLIP sim(image, true image) 0.82 → 0.79 / 0.62 / 0.50 / 0.35; PSNR ≈ flat (15–18); IG+MMGIA the same (text F1 0.90 → 0.15). Captions become CLIP-pleasing tokens ('1900 ankles ball on top stereo knights'). | `captures/phase2/b01_sweep_eval.txt`; image-only comparison `b01_sweep/img_lam*` | every CLIP row; the paper's "near-perfect text" claim under CLIP; the choice of λ / mode **The text-side gradient is the cause:** `CLIP_grad_mode: image` (CLIP on the image only) keeps text F1 1.00 at λ 0.01 and 0.1; at λ 0.1 it gives the best LPIPS-VGG of the GAN runs (0.606 vs 0.625 GIFD, 0.637 `full`) and the highest CLIP sim to the true caption (0.37). n = 2, 1 restart. | **Owner 2026-12-04: per-side λ — image 0.1, text 0.01** (`full` mode kept). Code: flat key `CLIP_lambda_txt` (`src/attack/closure.py:clip_side_weight`; the text-subset closure uses it, the image-subset closure the term weight; `same` = legacy), Hydra `attack.clip_lambda_img` / `attack.clip_lambda_txt` (`configs/attack/phase2_defaults.yaml`); tests T-B37 + T9. The combination itself has not been run (text-side 0.01 alone: F1 0.85 vs 0.85–1.00 run-to-run without text CLIP, n = 2) — one short confirm run (docs/EXPERIMENTS_v1.md §3 K1) when the owner allows. Tuning record: docs/EXPERIMENTS_v1.md §3.0. **X02 (2026-12-18, n = 30 per schedule) confirmed the text cost of 0.01:** CXGIA exp_conf ROUGE-1 0.76 vs GIFD 0.82, caption exact at the end 3 % vs 20 % (exact at some step 23 %); in a COCO trace the text-side term grows from 0.3 % of the text loss at the start to more than the matching loss at the end (exp_conf keeps λ ≥ e⁻²·λ₀). **Owner 2026-12-18: CXGIA (and ig_cxgia) text λ 0.001 + flat key `clip_txt_gate: conf`** (the text-side CWSF term off for good, per restart, once C_txt ≥ `early_stop_conf_txt` 0.995; `src/attack/closure.py:_clip_txt_gated`; default `none`); baselines (IG+MMGIA, GIFD+MMGIA) kept as published (0.01, no gate). Tests `tests/attack/test_clip_txt_gate.py`, TC-F8 |
| B38 | M | **The paper's θ stopping rule is not implemented, and as written it cannot stop each optimiser separately or detect success.** Algorithm 1 (`docs/main.tex:858`, θ in Table notation l.771) runs "until a fixed number of iterations or convergence on predefined θ for CLIP similarity" — sim(z_i, z_t), ONE number shared by both modalities. In the code `CLIP_convergence_threshold` (0.5) only logs (`src/attack/closure.py`, both "convergence" `logger.info` calls); `img_convergence_threshold` / `txt_convergence_threshold` (0.5) are passed in `config_m` (`src/pipeline/attack_run.py:499-500`) and never read (dead; `docs/PHASE0_SURVEY.md:56-57`); `stop_at_text_perf_match` compares with the ground truth (oracle, not an attack signal; off in every config). **Measured (existing sweep logs, no new run):** sim > 0.5 was logged only in the runs where image and caption co-adapt (B37: IG+MMGIA at every λ, 1499–2279 crossings per run; CXGIA `full` λ 0.3 / 1.0), never in the good runs (CXGIA `image` mode, `full` λ ≤ 0.1); a true COCO pair sits at sim 0.25–0.37 (`b01_sweep_eval.txt`, s(gen_i, gt_t)). So θ = 0.5 would stop failed runs and never stop good ones. | `docs/main.tex:858,771`; `captures/phase2/b01_sweep/*/*.log` (grep "convergence") | GPU-h (every run spends its full budget); the paper's "convergence on θ" sentence | **IMPLEMENTED 2026-12-08, ON by default; defaults set by the owner 2026-12-08 after the step-3 logging run (below)** (`src/attack/early_stop.py`; joint loops in `src/attack/joint.py`). Owner 2026-12-08 (rule as built): each optimiser (image, text; per restart) **stops at the plateau of its gradient-matching loss** (running best improved < δ relative over W steps); **convergence** (C_m ≥ θ_m for P consecutive steps) is recorded with a snapshot and does not stop — when it comes first the optimiser runs on to the plateau; the worst case is the fixed budget. The stopped side is frozen and the other keeps going against it. Results at BOTH points: the final entry as before plus a first entry `es_converged` or `joint_es_converged` (per side, the best converged restart's snapshot; never converged → final) with its own metrics row; `early_stop_<target>.json` per target (steps run, convergence step / layer, plateau steps, stop reason). GAN path (decision 2026-12-07): a plateau before convergence ends the layer, after convergence (or on the last layer) it ends the image search; the text then continues alone, capped at Σ image steps; while the image moves, the text window restarts at each layer (the text loss jumps with the new image). **W must exceed the loss rise after a layer change** (~10 steps in `b38_wiring/gan_stop*`: with the toy W = 10 image and text both "plateaued" at the first possible check of a layer). Flat keys `early_stop` = `stop` / `trace` / `none` (`trace` = log the per-step trace, full budget; legacy pin `none`), `early_stop_conf_img`, `early_stop_conf_txt`, `early_stop_patience`, `early_stop_window`, `early_stop_delta`, `early_stop_img_plateau` (values below). Not covered: the `mm` entry (unimodal floors, golden G6/G7; no paper preset). The GAN-free IG path decays the lr at 3/8, 5/8, 7/8 of the budget (MultiStepLR): a plateau before a decay stops a run the decay would have improved (confirmed by step 3, (a)). Found on the way: the run loop takes the text metrics (`table_Metrics_Text`) from the LAST result entry, so the convergence entry is put first. Checks: golden identical (`captures/phase2/b38_golden`); `trace` = `none` file for file (`b38_wiring/free_{none,trace}`, `gan_none` vs `gan_trace2`); stop runs exercise every branch (`b38_wiring/*stop*`). Tests: `tests/attack/test_early_stop.py`. Dead keys `img_convergence_threshold`, `txt_convergence_threshold` stay dead (superseded). **Step-3 logging run 2026-12-08** (`captures/phase2/b38_log`, `early_stop: trace`, COCO id 10, d6, 1 restart; CXGIA 13000 steps, IG+MMGIA 8000 / 8000; analysis `*_analysis.txt`): (a) **the image plateau rule as built stops at the wrong place on both paths** — every GIFD layer starts at the previous best, gets worse, and reaches its new best only in its last ~5 steps as the lr anneals (`get_lr`), so a W = 500 window fires at the first check in most layers and drops that layer's gain (layer 1: matching loss 0.090 at +500 vs 0.046 at layer end); on IG the image loss sits at 0.042–0.043 from step 2000 until the lr decay at 2999 then falls to 0.023 (PSNR 8.6 → 9.46), and W 500 / δ 0.01 would stop it at 2268; (b) image quality saturates before the loss does (CXGIA PSNR 12.52 at step 5000, 12.62 at 13000, while the loss still falls 2–7 % per layer), so image-side stopping saves ≈ nothing safely; (c) the **text** plateaus early and stays there: CXGIA token-F1 0.70 from step 1000 (final 0.72, noise 0.67–0.72), IG+MMGIA F1 1.0 from step 500; W 1000 / δ 0.01 stops the text at 3338 (CXGIA, F1 0.70) and 2014 (IG, F1 1.0), ~75 % of text steps saved; (d) C_img peaks at 0.982 (CXGIA) / 0.980 (IG): θ_img 0.99 never fires; θ_img 0.975 / P 50 fires at 5703 (CXGIA, where PSNR saturates) and 3798 (IG, after the first decay); θ_txt 0.995 / P 50 fires at 925 (CXGIA, F1 0.70) and 339 (IG, F1 1.0). One target, one restart: indicative only. **Owner decision 2026-12-08 (applied):** the image runs its budget (`early_stop_img_plateau: false`; its plateau is only logged; the image stop rules stay available with `true`); the text stops at its plateau with W 1000, δ 0.01; convergence θ_img 0.975, θ_txt 0.995, P 50. Golden re-check `captures/phase2/b38v2_golden` vs `b38_golden`: every loss, score, result, init, RNG, model and true gradient identical; only config_m (the early_stop default values, unused under the pin `none`, and the new key) and the output path in config.txt differ; G10 = the pre-existing B18 crash. **Step 4** (stop vs no stop, `captures/phase2/b38_cmp` vs `b38_log`, same target / restart / budgets; `b38_cmp/step4_compare.txt`): wall time −32 % on both (CXGIA 94 → 64 min, IG+MMGIA 62 → 42 min); text stopped at 3338 / 2014 as predicted. **IG+MMGIA: no quality cost** (image PSNR 9.46 → 9.49, final text identical, F1 1.0). **CXGIA: the image loses 0.5 dB** (PSNR 12.62 → 12.13, SSIM 0.180 → 0.167): identical up to layer 3, the gap opens at layer 4, the first layer after the text froze, and stays; the image ends at a higher matching loss (0.0210 vs 0.0199). Cause: the per-layer text "plateau" is not a real one — without stopping, the text matching loss kept falling 0.0013 → 0.0005 over the later layers (each new image layer gives it new room), and the image matches the joint gradient, so a frozen imperfect text leaves a residual. Text quality ≈ equal (F1 0.69 vs 0.72, BLEU 0.131 vs 0.094). Convergence points: CXGIA img 7002 (layer 6, PSNR 12.04), txt 925 (F1 0.70); IG img 3806 (PSNR 9.13), txt 339 (F1 0.90). One target. **Owner decision 2026-12-08 (option B, applied):** on the GAN path the text may stop only once the image search has ended (`early_stop_gan_txt_plateau: false`; with the defaults the GAN text runs its budget, so CXGIA saves ≈ nothing); GAN-free (IG-type) text stops at its plateau (−32 % wall, same quality). `true` = the step-4 behaviour. Checks: 420 tests pass; golden `captures/phase2/b38v3_golden` vs `b38v2_golden` identical in every loss, score, result, init, RNG, model and true gradient (only the new key in config_m and the output path in config.txt; G10 = B18 crash); CXGIA toy stop run with W 10 (`b38_optB/gan_stop`) = `b38_wiring/gan_trace2` in all 88 files, every text plateau logged as "the image still moves". **Owner 2026-12-11 (speed): option B reversed: `early_stop_gan_txt_plateau: true` in every paper preset. Measured: on the GAN path it fires only in layers of ≥ `early_stop_window` steps (not at 13 × 200; `docs/reviews/speed_optimizations_PHASE2.md` §2).** |
| B34 | L | `reconstruction_costs`: `cost_fn='simlocal'` adds `1 - cos·w` (the weight multiplies only the cosine, not the term), and the `topk-2` branch is unreachable (`indices='topk-2'` hits `raise ValueError()` first) | `src/attack/costs.py:59,75,124-127`; found in step 6 | none of the committed configs (all use `sim_cmpr0` = cosine) | open |
| B39 | L | a GIFD/DCBA layer with **0 steps** crashes: `invert_biggan` assigns `ys_for_gen` only inside the step loop, so `steps[i] = 0` → `UnboundLocalError` (`src/attack/joint.py:294`) | found 2026-12-05: `cxgia` on CIFAR-100 with `dcba.total=13` → `gaussian_steps(13, 13, 5, 13) = [0,0,0,0,1,…]` (`captures/phase2/b11_share/cifar_d6.log`) | toy / smoke budgets only: the paper budget gives 109–1943 steps per layer (`gaussian_steps(13000, 13, 5, 13)`); B38 early stopping can also end a layer early | fixed 2026-12-07: a 0-step layer computes `ys_for_gen` and generates the layer's image once (no optimisation) before the (empty) step loop; runs with ≥ 1 step per layer are unchanged. Check: the crashing command reruns (`captures/phase2/b39_check`, exit 0) |
| B40 | M | **The text convergence metrics** (`length_iter`, `perf_iter`, … — the paper's MSGI text table, `docs/main.tex:1013`) were computed only on the GAN-free path (CXGIA / GIFD-type runs had none), kept ONE record for all restarts (the first restart to get there set it, not the reported one) and were checked only every 50 iterations | `src/attack/joint.py:444-451, 571-593` (pre-fix); found in the Group 3 report 2026-12-09 | MSGI text table; any text-convergence number | **fixed 2026-12-09** (Group 3): `text_convergence: reported` (default; legacy pin `legacy`) — one record per restart, checked after EVERY text step on both joint paths (`src/attack/text_convergence.py`); the run loop gets the record of the restart whose text is reported (GAN-free: the `choose_optimal` text pick; GAN path: the restart behind `Best_first_<last>_layer`); `choose_optimal` now records the restart it returns (`self.last_optimal_index`, `src/attack/gifd.py`; return value unchanged). Step numbers: GAN-free = iteration, GAN path = cumulative text step. Tests `tests/attack/test_text_convergence.py`. Checks: golden `captures/phase2/g3_golden` vs `b38v3_golden` identical in every loss, score, result, init, RNG, model, true gradient and metric table incl. `table_Metrics_Text.csv` (only the two new pin keys in config / config_m / table_configs.csv and the output path differ; G10 = B18 crash); GPU `captures/phase2/g3_check`: IG+MMGIA (COCO id 10, step-3 budget, oracle stop) length 126 / exact 232 per step vs the legacy 150 / 250 every 50, BLEU / ROUGE 1.0 on the exact caption; CXGIA toy (260 steps, 2 restarts): GAN-path record, reported restart 1 (exact at 195) while restart 0 was exact at 111, per-entry columns for all 27 entries |
| B41 | M | **Paper claim vs measurement (owner):** the paper calls the text reconstruction "near-perfect" and uses the image as the main benchmark (`docs/main.tex:948, 1013`); CXGIA on COCO id 10, d6 reached token F1 0.70 with scrambled words in both B38 runs (`captures/phase2/b38_log`, `b38_cmp`), while IG+MMGIA was exact. Lead (2026-12-09, `captures/phase2/g3_check/cxgia_toy`): a 260-step CXGIA run on the same target reached the exact caption (restart 0 at text step 111, restart 1 at 195), so the GAN-path text can be exact and the full-budget run may drift away from it (or differ by its longer per-layer schedule); the B40 record shows which on the paper runs | one target | the paper's text claim and the choice of the image as the only benchmark | **owner** (raised 2026-12-09): check on the paper runs, which now record clean per-entry BLEU / ROUGE (B16) and the per-restart convergence steps (B40); no code change. **Measured on the paper runs (X02 + X13, 2026-12-18):** caption exact at the end / at some step: IG 93 / 98 %, IG+MMGIA 38 / 85 %, GIFD 20 / 28 %, CXGIA (exp_conf, text λ 0.01) 3 / 23 % — the drift is real and mostly from the text-side CLIP term (B37 change for CXGIA); the remaining GIFD vs IG gap is the GAN path itself (constant text lr 0.1 across layers, `src/attack/joint.py:282-285`, vs the GAN-free path's decay, `joint.py:528-532`; reported text = the best-image layer's, `joint.py:182-187`) — not changed (it would move the baselines). BLEU-4 is degenerate on 8–13-token captions (≈ 20 % of CXGIA runs BLEU 0 with ROUGE-1 ≥ 0.8): report ROUGE and the exact rate |
| B46 | M | CLIP side rule `'img' in indices`: with `img_indices='def'` or a list subset (programmatic MSGI) the image closure got the text-side CLIP term / λ | `src/attack/closure.py:41,181,356,446` at f4e1bfc; the GAN joint path passes `modality='img_txt'` to both closures (`joint.py:279,331,373`), so `modality` cannot replace it | X05 / X07 lists, X09 / X10 `def` + CLIP | **fixed 2026-12-10** (prep Phase A): `_gradient_closure(…, side='img'\|'txt')` from every caller (`closure_side`); `side=None` = the old rule (no pin needed: every golden / paper subset string names its side). Test TA-B46 `tests/attack/test_phase_a.py` |
| B52 | M | **patch prior applied to victims without patches**: on a ResNet image path the run loop still applied it, with the name-rule patch size 8 (`mome_resnet18_full`) | prep Phase A V7 (`captures/prep/pa_gpu/v7_*`: `[resolve] WARNING … patch_size=8`) | every ResNet run (X05–X07, X18) | **fixed 2026-12-10** (owner: no patch prior on ResNet): `attack_run.gate_patch_prior` sets it to 0 and logs `[gate] patch prior OFF … (B52)`; pin `patch_prior_vit_only: false` (G8). Test TA-B52 |
| B53 | L | **patch prior form ≠ GradViT**: the code summed SQUARED boundary differences; GradViT Eq. 8 sums the l2 norm per boundary (α₁ 1e-4) | `src/attack/priors.py:11-33`; GradViT §3.4.1 / §4.3 (prep Phase A V1) | every image run with the prior | **fixed 2026-12-10** (owner: GradViT form): `patch_prior_form: gradvit` (default; `squared` = pre-fix, pinned in golden). Weight unchanged at 1e-5 (X08 sweeps ×0.1–×10, i.e. up to GradViT's 1e-4). Test TA-B53 |
| B50 | M | the attack never logged λ(t), w_m, C_m or CLIP sim per step; per-term losses raw only, GAN-free path only, every 100 its | `docs/reviews/review_implementations_REPORT.md` §4.2 | X01, X02, X04, X08 | **fixed 2026-12-10** (prep Phase C F1): `trace_every` (paper presets 50; DEFAULT 0) → `trace_<target>.jsonl`, raw + weighted terms, λ, w_m, C_m, Q_m, CLIP sim, wall; `trace_eval_every` adds LPIPS / PSNR / CLIP-vs-true-image. Changes nothing (TC-F1, smoke A vs B) |
| B54 | L (legacy, D4) | **legacy defences are adaptive and the repo's CENSOR is not usable on FedCola**: `defense_method` also clips / compresses the *dummy* gradient inside the closure (`src/attack/closure.py`, defence block), i.e. the attacker knows the defence; `defense.orthogonal_gradient` (`defense.py:168`) scores candidates with CrossEntropy on `model(ground_truth)` (not the FedCola pair loss), never uses `epsilon`, and returns the TRUE gradient unchanged when no candidate lowers the loss | read 2026-12-10 (prep Phase C) | none in the plan | **not fixed (D4)**: the paper path uses the new non-adaptive `defence` key (`src/defences/`, F7); the validator refuses both keys together. CENSOR adapted (FedCola loss, always release the best candidate) is in the backlog |
| B55 | L | **`aggregate.py` V4 check refuses comparisons whose axis changes the victim's gradient by design**: a different model (R0 `model`) or a different victim caption (X11 `pairing: unrelated`) gives a different true gradient, and the check aborts the whole compare table | `scripts/exp/aggregate.py:85-93`; R0 run 2026-12-11 (`REFUSED: rd6 vs d6 … sha256 differs`) | R0 (backlog), X11 | **fixed 2026-12-18**: opt-in `same_gradient: false` on a `compare` entry (set on X11 `pairing` and R0 `model`) skips V4 for that entry only; its rows carry `same_gradient = False` (all others True) in `<XID>_compare.csv`; a non-boolean value is refused (`scripts/exp/aggregate.py`). Tests TB-5 / TB-5b (`tests/exp/test_exp_tools.py`). Run keys unchanged (`plan.py --check X11` OK) |

## Implementation reference — Phase 1 (to be designed in the Phase-1 report)

Phase 1 starts only after the golden noise floor is zero and the Phase-1 report is confirmed. Planned
scope (each item behaviour-preserving, proved by `scripts/verify_refactor_equivalence.py`):
1. Hydra config tree (`configs/`) with orthogonal groups; old flat YAMLs reachable as presets.
2. One attack entry point; per-run folder naming, resolved-config snapshot, `runtime_report.json`,
   `target_selection.json`.
3. Victim registry + inferred dims (embed dim, text length, patch size, BigGAN z-dim / classes / layer count,
   DCBA lists from `(i_total, l_p, σ)` — all verified identical to the hardcoded values on every config).
4. Preflight gates that pass on current behaviour (text length = position table, non-empty subsets,
   batch size 1).
5. Tests (`tests/`): frozen-copy tests for refactored modules, gate tests, DCBA generator test.

## Deferred / future work

- Rung-1 pipeline round-trip check and rung-2 BigGAN capacity ceiling (`MAIN_CONTEXT.md` validation ladder):
  same pipeline with the gradient term swapped for a direct image-space loss against the known target.
- Real-data golden runs for COCO/Flickr on AWS (CPU) once data is available.
- Unified metrics schema with a `variant` column (`attack` / `upper_bound*`) and AVG rows.

## Standard output layout (current code)

```
<output_dir>/<exp_name>_num_images_<n>_defense_<d>_<Mon.DD_HH.MM.SS>/
  main.log  experiment_config_<ts>.yml  table_configs.csv
  legacy_config.yml  cli_args.json  target_selection.json  runtime_report.json   (Phase-1 step 5)
  config.yaml  config.txt                                                       (run_attack.py only)
  epoch_0/
    <tid>_gt.png  <tid>_gt.txt
    layer<l>/ Best_first_<l>_layer/   (GIFD)   |   joint/ geiping/  (GAN-free)
        table_<exp_name>.csv  <tid>_gen.png  <tid>_gen.txt
    table_Metrics.csv  table_Metrics_Text.csv  table_0_epoch_{input,noise}_gradient_norm.csv
```
`epoch_0` is the only epoch (`train_epochs: 1`, training skipped).

## Daily update protocol (required)
1. Completed today  2. Open issues  3. Next-day first tasks (3–5, ordered)
4. Command(s) that currently work + expected behaviour  5. Config/schema changes (added/renamed keys)
