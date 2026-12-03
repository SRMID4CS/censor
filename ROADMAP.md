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
- Phase 2 report (bug fixes from the ledger) — awaiting the owner's go.

### Next tasks (ordered)
1. Phase 2 report: one fix per ledger item, each with its expected numeric effect and a golden re-baseline plan;
   owner decisions first (B01, B04, B05, B11, B13, B32 seed 123, B33, image_norm sharing, IG budget, CIFAR target ids).

### Commands that work now
- `python -m pytest tests -q` → 369 passed, 1 xfailed (T1 DCBA, T2 adapter equality, T3/T4 resolvers + gates,
  T5 adapter/validate, T6 run records, T7 reconstructor split, T8 floors, T9 paper presets, golden tooling).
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
| B01 | H | CLIP term passes no gradient to image/text; acts only via fusion weights / λ(t) | `reconstruction_algorithms.py:1784-1806,1884-1902`; probe | all +CLIP / MMGIA / CWSF rows | owner |
| B02 | H | COCO/Flickr victim input normalised 0.5/0.5, attack uses ImageNet stats | `data_processing.py:171`, `consts.py:45-61` | COCO/Flickr image numbers | open |
| B03 | H | SSIM/LPIPS on normalised tensors, PSNR on `[0,1]` | `run_joint_mm_rec.py:696-701` | SSIM/LPIPS columns | open |
| B04 | M | text-side CLIP term uses the random dummy image, not the GAN image | `:2071-2073,2139` | text R_cross | owner |
| B05 | M | GAN-free joint: both optimisers own both modalities | `:2397-2398` | IG / MMGIA rows | owner |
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
| B30 | L | Flickr unimodal label map iterates `set(str)` → depends on `PYTHONHASHSEED` | `flickr30k.py` (`list(set(self.images))`) | Flickr img/txt client labels | open |
| B31 | M | committed unimodal / text / older-MM YAMLs lack keys `run_mm_rec.py` reads → `KeyError` (`CLIP_loss`, `patch_prior`, `skip_model_training`, `init_ys`, …): `run-cifar100-img.sh`, `run-cifar100-gen-img.sh` (after the attack), `run-mm-txt.sh` crash today | golden G6/G7/G10 first capture | unimodal-client results cannot be regenerated from the repo | open |
| B32 | H | GAN-free configs have empty `set_seed:` → `construct_model` draws the victim seed from the **unseeded** global numpy RNG: every IG / MMGIA run attacks a differently initialised victim (random text path), unlike GAN-based runs (seed 123); baselines are not reproducible and not paired with GIFD/CXGIA | `inversefed/nn/models.py:22-29`; `configs_gan_free_*`, `configs_joint_fedcola_*` (`set_seed:` empty); first golden noise-floor check: G3 victim weights differed between two runs | fairness of every GAN-free vs GAN-based comparison; reproducibility of IG / MMGIA rows (the CSV `seed` column records which victim each old run used) | owner |
| B33 | M | GPU runs are not deterministic: the run loop sets `torch.backends.cudnn.benchmark = inversefed.consts.BENCHMARK` (`True`) at import, and `inversefed.utils.set_deterministic()` (benchmark off, cudnn deterministic) is defined but never called on the paper path; `runtime_report.json` records `cudnn_benchmark: true` | `inversefed/consts.py:5`, `src/pipeline/attack_run.py:44`, `inversefed/utils.py:70-73` (no caller); found in step 5 | repeatability of GPU runs (AWS L4); golden captures are CPU and unaffected | Phase 2 (owner: determinism vs speed on GPU) |
| B35 | L | recorded sample ids wrong: `target_id = target_id_` ran inside the per-layer results loop, so every per-layer table after the first recorded the *next* index (`id + 1` for `num_images=1`); the batched selection logged `next - 1` (wrong ids, `target_selection.json` and `{tid}_gen.png` names when `target_id_increment != 1`); `Metrics` used `target_id - 1` | `src/pipeline/attack_run.py` (before fix :521-535, :823-828); legacy `run_rec.py:267-280,440-455` has the same code (D4, unchanged); found 2026-12-03 in a CIFAR smoke run | joining per-layer tables by `target_id`; old run dirs: trust `table_Metrics*.csv` / `*_gen.png` names (right for `num_images=1`), not per-layer `target_id` | fixed 2026-12-03: all tables record `tid_list[0]`, the batched path records the index it read |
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
