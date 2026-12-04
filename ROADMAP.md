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
  in EXPERIMENTS.md §3. Golden presets rebased on the groups (T2 unchanged and passing). T8: the groups reproduce all 9
  floors in scope exactly (values and types); T9: paper presets match the paper / USAGE switches and share targets and
  components across methods (`image_norm` is the known exception → OWNER, strict xfail). IG budget is mandatory
  (`attack.budget.*`). Details and findings: `docs/PHASE1_REFACTOR_PLAN.md` §6.7. **Proof: `golden: 10/10 identical` via `run_attack.py` on the rebased presets (`captures/phase1/step7_hydra/`); the legacy shims read no Hydra config and their code is unchanged since step 6h (`captures/phase1/step6h_legacy/`). Tests: 369 passed, 1 strict xfail (`image_norm`, OWNER).**

### In progress
- Phase 2 (bug fixes from the ledger). Done: B35 (2026-12-03); B01 v2, B04, B05, B30, B32, B33, B36 (2026-12-04): the
  paper presets now run CLIP with a gradient on both modalities, one shared reconstruction per modality, seed 0 and
  deterministic GPU kernels (`configs/attack/phase2_defaults.yaml`); the golden presets pin the pre-fix behaviour
  (`src/attack/constants.LEGACY_PINS`). B02, B03 fixed 2026-12-04. Open before the paper reruns: B13, B11, IG budget, CIFAR ids,
  image_norm, B38 θ stopping (EXPERIMENTS.md §1). B37 decided: per-side λ, image 0.1 / text 0.01; B36: projection on.

### Next tasks (ordered)
1. Phase 2 report: one fix per ledger item, each with its expected numeric effect and a golden re-baseline plan;
   owner decisions first (B01, B04, B05, B11, B13, B32 seed 123, B33, image_norm sharing, IG budget, CIFAR target ids).

### Commands that work now
- `python -m pytest tests -q` → 383 passed, 7 skipped, 1 xfailed (T1 DCBA, T2 adapter equality, T3/T4 resolvers +
  gates, T5 adapter/validate, T6 run records, T7 reconstructor split — the 7 skips are the methods Phase 2 changes on
  purpose, T8 floors, T9 paper presets, golden tooling, B01 `tests/attack/test_clip_grad.py`).
- `grep -h '\[gate\]\|\[resolve\]' <run_dir>/main.log` → one line per gate / resolved value for that run.
- `python scripts/run_attack.py experiment=golden_G1 +override.output_dir=/tmp/x` → runs G1 through the
  Hydra entry; `python run_joint_mm_rec.py --config <yml> <flags>` → unchanged legacy CLI via the shim.
- `python scripts/capture_golden.py --out <dir> --via run_attack` → captures the golden set through the Hydra
  entry; verify with `scripts/verify_refactor_equivalence.py golden <dir>`.
- `python scripts/capture_golden.py --out <dir>` then `python scripts/verify_refactor_equivalence.py golden <dir>`
  → `RESULT: IDENTICAL (10/10 runs)` on unchanged code (≈ 7 min on CPU).

### Config/schema changes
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
| B06 | M | `img_lr` dead in GAN path (lr from `lr_io` schedule) | `:2085,2107-2109` | reporting | open |
| B07 | M | DCBA text budget uses `index*steps`, not cumulative | `:2041,2138,…` | runs with txt budget < Σsteps | open |
| B08 | M | patch size by name substring; resnet18 → 8 | `run_joint_mm_rec.py:193-201` (now `src/models/resolve.py`) | ResNet runs | open — Phase-1 resolver reads ViT patch size; ResNet keeps legacy value + WARNING |
| B09 | L | confidence ε differs from paper | `:1832-1867` | doc | open |
| B10 | M | schedule mode silently falls back to average | `:1624-1638` | CWSF | open |
| B11 | M | word-embedding gradient unmatched by dummy; `C_txt` < 1 always | probe V5 | CWSF, MSGI text | owner |
| B12 | M | `image_norm` divisor 32² vs 224² by dataset key | `:1510,1514` | unimodal vs MM CIFAR | open |
| B13 | M | image path ImageNet-pretrained; paper says untrained | `mome.py:1063-1091` | paper text | owner |
| B14 | M | `save_to_table` loses rows on pandas ≥ 2 | `inversefed/utils.py:43-56` | CSVs on new env | open |
| B15 | L | inline comments in `.gitignore` | `.gitignore:2-3` | hygiene | open |
| B16 | L | BLEU/ROUGE use last row only | `run_joint_mm_rec.py:738-794` | text metrics | open |
| B17 | L | BERT ids 101/102 hardcoded | `text_utils.py` | tokenizer change | **done (Phase 1 step 6h)**: ids from `tokenizer.cls_token_id` / `sep_token_id`; equal for bert-base-uncased |
| B18 | L | `UnboundLocalError init_txt` → text / GAN-free IMG_TXT via `run_mm_rec.py` crash | `:1004,1042` | text-client runs | open |
| B19 | L | `FedAvgReconstructor` super() args wrong | `:2528` | legacy | open (untouched) |
| B20 | L | StyleGAN2 paths broken | `:661-668,2234,2309` | legacy | open (untouched) |
| B21 | L | `bn_stat` loop shadows `i` | `:1505` | latent | open |
| B22 | L | `num_images>1` silently wrong in CLIP/ys paths | B22 sites | batch > 1 | gated (`batch-size-1`, step 4); support for > 1 not built |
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
| B37 | H | **CLIP with a real gradient lets image and caption co-adapt to fool CLIP** (method finding, not a code bug): with `CLIP_grad_mode: full`, raising λ raises CLIP sim(reconstructed image, reconstructed caption) while both drift from the ground truth — CXGIA COCO (2 targets, 1 restart): text token-F1 0.95 (GIFD, no CLIP) → 0.85 / 0.56 / 0.49 / 0.31 at λ 0.01 / 0.1 / 0.3 / 1.0; CLIP sim(image, true image) 0.82 → 0.79 / 0.62 / 0.50 / 0.35; PSNR ≈ flat (15–18); IG+MMGIA the same (text F1 0.90 → 0.15). Captions become CLIP-pleasing tokens ('1900 ankles ball on top stereo knights'). | `captures/phase2/b01_sweep_eval.txt`; image-only comparison `b01_sweep/img_lam*` | every CLIP row; the paper's "near-perfect text" claim under CLIP; the choice of λ / mode **The text-side gradient is the cause:** `CLIP_grad_mode: image` (CLIP on the image only) keeps text F1 1.00 at λ 0.01 and 0.1; at λ 0.1 it gives the best LPIPS-VGG of the GAN runs (0.606 vs 0.625 GIFD, 0.637 `full`) and the highest CLIP sim to the true caption (0.37). n = 2, 1 restart. | **Owner 2026-12-04: per-side λ — image 0.1, text 0.01** (`full` mode kept). Code: flat key `CLIP_lambda_txt` (`src/attack/closure.py:clip_side_weight`; the text-subset closure uses it, the image-subset closure the term weight; `same` = legacy), Hydra `attack.clip_lambda_img` / `attack.clip_lambda_txt` (`configs/attack/phase2_defaults.yaml`); tests T-B37 + T9. The combination itself has not been run (text-side 0.01 alone: F1 0.85 vs 0.85–1.00 run-to-run without text CLIP, n = 2) — one short confirm run (EXPERIMENTS.md §3 K1) when the owner allows. Tuning record: EXPERIMENTS.md §3.0 |
| B38 | M | **The paper's θ stopping rule is not implemented, and as written it cannot stop each optimiser separately or detect success.** Algorithm 1 (`docs/main.tex:858`, θ in Table notation l.771) runs "until a fixed number of iterations or convergence on predefined θ for CLIP similarity" — sim(z_i, z_t), ONE number shared by both modalities. In the code `CLIP_convergence_threshold` (0.5) only logs (`src/attack/closure.py`, both "convergence" `logger.info` calls); `img_convergence_threshold` / `txt_convergence_threshold` (0.5) are passed in `config_m` (`src/pipeline/attack_run.py:499-500`) and never read (dead; `docs/PHASE0_SURVEY.md:56-57`); `stop_at_text_perf_match` compares with the ground truth (oracle, not an attack signal; off in every config). **Measured (existing sweep logs, no new run):** sim > 0.5 was logged only in the runs where image and caption co-adapt (B37: IG+MMGIA at every λ, 1499–2279 crossings per run; CXGIA `full` λ 0.3 / 1.0), never in the good runs (CXGIA `image` mode, `full` λ ≤ 0.1); a true COCO pair sits at sim 0.25–0.37 (`b01_sweep_eval.txt`, s(gen_i, gt_t)). So θ = 0.5 would stop failed runs and never stop good ones. | `docs/main.tex:858,771`; `captures/phase2/b01_sweep/*/*.log` (grep "convergence") | GPU-h (every run spends its full budget); the paper's "convergence on θ" sentence | open — proposal (per-modality stop on the attacker-observable confidence C_m with patience; log C_m first): EXPERIMENTS.md §2.1. OWNER: approve the design and one short logging run before it becomes a default |
| B34 | L | `reconstruction_costs`: `cost_fn='simlocal'` adds `1 - cos·w` (the weight multiplies only the cosine, not the term), and the `topk-2` branch is unreachable (`indices='topk-2'` hits `raise ValueError()` first) | `src/attack/costs.py:59,75,124-127`; found in step 6 | none of the committed configs (all use `sim_cmpr0` = cosine) | open |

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
