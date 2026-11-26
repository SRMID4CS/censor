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

- **First golden attempt (2026-11-26) — invalid, kept at `golden_attempt1_invalid*/`.** It found three
  things: (1) committed unimodal/text YAMLs crash on missing keys → B31; golden runs now complete them with
  an explicit, listed `add_keys` block; (2) GAN-free runs attack a different random victim every time → B32;
  the capture wrapper now seeds the *global* numpy/python RNG to 0 before the entry runs, which pins that
  draw while still executing the `set_seed: None` path; (3) per-row CSV names embed the timestamped
  `exp_name` → the verifier now normalises it. The Flickr fixture run passes `--reduce_samples 24`
  (Flickr raises if the train split is smaller than `reduce_samples`; the train split is not attacked).
  Those two `golden_attempt1_invalid*` directories can be deleted by the owner.

- **Golden baseline captured (2026-11-26)** — `golden/` (10 runs, 96 MB, CPU, 8 threads, git `528f595` +
  uncommitted docs/tools; no source file changed). Noise floor: re-capture `golden_rerun/` →
  `scripts/verify_refactor_equivalence.py golden golden_rerun` = **`RESULT: IDENTICAL (10/10 runs)`**
  (report: `golden_rerun/EQUIV_REPORT.txt`). G10 records the B18 `UnboundLocalError` at
  `reconstruction_algorithms.py:1004` as intended. Wall time per run 5–97 s. **Phase-0 exit gate met.**

### In progress
- Phase-1 report `docs/PHASE1_REFACTOR_PLAN.md` — awaiting owner confirmation (P1-D1 shims, P1-D2 module
  split). No Phase-1 code before that.

### Next tasks (ordered)
1. Owner: confirm/adjust the Phase-1 plan; decide B32 (explicit seed for GAN-free runs) for Phase 2.
2. Phase-1 step 1: `configs/` tree + `src/config/*` + adapter-equality and DCBA tests.
3. Phase-1 step 2: shared pipeline + `scripts/run_attack.py`; golden through the new entry → IDENTICAL.

### Commands that work now
- `python scripts/capture_golden.py --out <dir>` then `python scripts/verify_refactor_equivalence.py golden <dir>`
  → expect `RESULT: IDENTICAL (10/10 runs)` on unchanged code (≈ 7 min on CPU).
- `python -m pytest tests -q` → 6 passed.

### Phase-2 bug ledger

Detail and evidence for every row: `docs/PHASE0_SURVEY.md` §8. Status: `open` = not fixed (Phase 2);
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
| B08 | M | patch size by name substring; resnet18 → 8 | `run_joint_mm_rec.py:193-201` | ResNet runs | open |
| B09 | L | confidence ε differs from paper | `:1832-1867` | doc | open |
| B10 | M | schedule mode silently falls back to average | `:1624-1638` | CWSF | open |
| B11 | M | word-embedding gradient unmatched by dummy; `C_txt` < 1 always | probe V5 | CWSF, MSGI text | owner |
| B12 | M | `image_norm` divisor 32² vs 224² by dataset key | `:1510,1514` | unimodal vs MM CIFAR | open |
| B13 | M | image path ImageNet-pretrained; paper says untrained | `mome.py:1063-1091` | paper text | owner |
| B14 | M | `save_to_table` loses rows on pandas ≥ 2 | `inversefed/utils.py:43-56` | CSVs on new env | open |
| B15 | L | inline comments in `.gitignore` | `.gitignore:2-3` | hygiene | open |
| B16 | L | BLEU/ROUGE use last row only | `run_joint_mm_rec.py:738-794` | text metrics | open |
| B17 | L | BERT ids 101/102 hardcoded | `text_utils.py` | tokenizer change | open |
| B18 | L | `UnboundLocalError init_txt` → text / GAN-free IMG_TXT via `run_mm_rec.py` crash | `:1004,1042` | text-client runs | open |
| B19 | L | `FedAvgReconstructor` super() args wrong | `:2528` | legacy | open (untouched) |
| B20 | L | StyleGAN2 paths broken | `:661-668,2234,2309` | legacy | open (untouched) |
| B21 | L | `bn_stat` loop shadows `i` | `:1505` | latent | open |
| B22 | L | `num_images>1` silently wrong in CLIP/ys paths | B22 sites | batch > 1 | open |
| B23 | L | `torch.manual_seed(123)` at import of `defense.py` | `defense.py:23` | reproducibility | open |
| B24 | M | `txt_shape` hardcoded `(10 or 20, 384)` | `run_joint_mm_rec.py:597-600` | new datasets/victims | Phase 1 (identical values) |
| B25 | L | `Bimagenet_io_mean` typo | `consts.py:39` | legacy | open (untouched) |
| B26 | M | `num_classes = 25499` for every FedCola victim | `inversefed/nn/models.py:171` | unimodal client rows | open |
| B27 | M | which result row is reported was undefined | `table_Metrics.csv` | tables | **decided: `Best_first_*`** |
| B28 | L | config mutated at runtime; saved ≠ effective | `:51-137,525-565` | provenance | open |
| B29 | L | YAML `None` is the string `'None'`, not null | configs | defence switch | open |
| B30 | L | Flickr unimodal label map iterates `set(str)` → depends on `PYTHONHASHSEED` | `flickr30k.py` (`list(set(self.images))`) | Flickr img/txt client labels | open |
| B31 | M | committed unimodal / text / older-MM YAMLs lack keys `run_mm_rec.py` reads → `KeyError` (`CLIP_loss`, `patch_prior`, `skip_model_training`, `init_ys`, …): `run-cifar100-img.sh`, `run-cifar100-gen-img.sh` (after the attack), `run-mm-txt.sh` crash today | golden G6/G7/G10 first capture | unimodal-client results cannot be regenerated from the repo | open |
| B32 | H | GAN-free configs have empty `set_seed:` → `construct_model` draws the victim seed from the **unseeded** global numpy RNG: every IG / MMGIA run attacks a differently initialised victim (random text path), unlike GAN-based runs (seed 123); baselines are not reproducible and not paired with GIFD/CXGIA | `inversefed/nn/models.py:22-29`; `configs_gan_free_*`, `configs_joint_fedcola_*` (`set_seed:` empty); first golden noise-floor check: G3 victim weights differed between two runs | fairness of every GAN-free vs GAN-based comparison; reproducibility of IG / MMGIA rows (the CSV `seed` column records which victim each old run used) | owner |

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
