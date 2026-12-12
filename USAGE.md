# Usage Guide — censor (CXGIA)

Practical reference: commands, configs, model registry, metrics and output files, **for the current
(pre-refactor) code**. No implementation details (`ROADMAP.md`); no research context (`MAIN_CONTEXT.md`);
the run matrix is in `EXPERIMENTS.md`.

> **Environment.** WSL Ubuntu, conda env `censor`. From Windows:
> `wsl -e bash -lc "cd /mnt/d/repos/censor && conda activate censor && <command>"`, or call
> `~/miniconda3/envs/censor/bin/python` directly.

## 1. Common runs

Every run is a shell wrapper that passes ~45 FedCola flags plus one YAML. Edit `root=` at the top of the
wrapper (it defaults to the AWS path `/home/ubuntu/mnt-disk/repos/censor/data/`, which needs the trailing
slash) and `output_dir` in the YAML.

```bash
# 1. CXGIA / GIFD (+MMGIA): BigGAN image + GAN-free text, FedCola-d6
bash run-joint-cifar-biggan.sh     # configs_joint_biggan_fedcola_cifar100_mm_img_txt.yml
bash run-joint-coco-biggan.sh      # configs_joint_biggan_fedcola_coco_mm_img_txt.yml
bash run-joint-flickr-biggan.sh    # configs_joint_biggan_fedcola_flickr_mm_img_txt.yml
# 2. IG / MMGIA (GAN-free joint)
bash run-joint-cifar.sh  ;  bash run-joint-coco.sh  ;  bash run-joint-flickr.sh
# 3. Unimodal image client (IG / GIFD)
bash run-cifar100-img.sh ;  bash run-cifar100-gen-img.sh ;  bash run-mm-img.sh ;  bash run-mm-gen-img.sh
# 4. Hydra entry — same run loop as the wrappers; a run = model= targets= attack= (+ paths=), see §1.1
python scripts/run_attack.py model=fedcola_d6 targets=coco_mm attack=cxgia                 # the full method
python scripts/run_attack.py paths=aws_g6 model=fedcola_d12 targets=cifar100_mm attack=gifd
python scripts/run_attack.py experiment=golden_G1 +override.output_dir=/tmp/g1              # a golden preset
# 5. Golden baseline (Phase 0/1 of the migration) — CPU, deterministic
python scripts/make_synthetic_fixtures.py                 # COCO/Flickr layout fixtures (no real data)
python scripts/capture_golden.py --out captures/phase1/<name>_legacy   # re-capture the golden set (tests/golden/golden_set.yaml)
python scripts/verify_refactor_equivalence.py golden captures/phase1/<name>_legacy   # must say RESULT: IDENTICAL
python scripts/capture_golden.py --out captures/phase1/<name>_hydra --via run_attack   # same set through the Hydra entry
```

`run_joint_mm_rec.py` and `run_mm_rec.py` are thin shims over `src/pipeline/attack_run.py` (variants `joint`
and `mm`); their CLI and YAML format are unchanged.

### 1.1 Hydra groups (`configs/`, `scripts/run_attack.py`)

| Group | Choices | Owns |
|---|---|---|
| `paths=` | `local_wsl`, `aws_g6` | `--data_path`, `output_dir`, `model_load_dir`, `data_path` (env `CENSOR_DATA_ROOT`, `CENSOR_OUTPUT_ROOT`) |
| `model=` | `fedcola_d6`, `fedcola_d12`, `resnet18_full` | `--model_name`, `--pretrained` |
| `targets=` | `cifar100_mm`, `coco_mm`, `flickr30k_mm`, `cifar100_img`, `coco_txt` | client type, dataset, attacked ids, `--seq_len`, client list, the paper's DCBA calibration (`targets.dcba`) |
| `attack=` | `ig`, `ig_mmgia`, `gifd`, `gifd_mmgia`, `cwf`, `cwsf`, `cxgia`, `msgi` (paper methods); `base_*` (the committed floors) | method switches, budgets, regularisers, CLIP and GIFD blocks, seed, run-loop variant |
| `experiment=` | `golden_G1`…`golden_G10`, `floor/<committed yaml stem>` | fixed reproducible runs |

Each flat key has exactly one owner group (the adapter refuses a key or FedCola flag set twice). Change a value with
`attack.flat.<key>=…` / `targets.flat.<key>=…`; `attack.flat.dcba.{peak_layer,sigma}=…` regenerates `steps`. `???`
marks an owner-mandatory value: `attack=ig` / `ig_mmgia` need `attack.budget.img_max_iterations=… attack.budget.txt_max_iterations=…`
(the paper does not state the IG budget; the committed 20 / 20 is a smoke value). `experiment=floor/<stem>`
reproduces `configs_<stem>.yml` exactly (test T8). The run folder is `<output_dir>/<attack>_<targets>_<model>_…`.

Known not to run today: text-only and GAN-free multimodal runs through `run_mm_rec.py`
(`run-mm-txt.sh`, `run-mm-img-txt.sh`, `run-flickr30k-txt.sh`, `run-flickr30k-mm-img-txt.sh`,
`run-cifar100-mm.sh`) — ledger B18.

### Which knobs switch the paper's methods (joint YAML)

| Method (paper) | `img_recon_method` | `CLIP_fused_loss` | `CLIP_confidence_loss` | `CLIP_confidence_schedule` |
|---|---|---|---|---|
| IG | `GAN_free` | `-1` | `-1` | `False` |
| IG + CLIP (MMGIA) | `GAN_free` | `0.01` | `-1` | `False` |
| GIFD | `GAN_based` | `-1` | `-1` | `False` |
| GIFD + MMGIA | `GAN_based` | `0.01` | `-1` | `False` |
| CWF (no scheduling) | `GAN_based` | `-1` | `0.01` | `False` |
| CXGIA (CWSF) | `GAN_based` | `-1` | `0.01` | `global_min` |

**Phase-2 defaults (every paper preset, `configs/attack/phase2_defaults.yaml`).**

| Key | Default | Meaning |
|---|---|---|
| `CLIP_grad_mode` | `full` | The CLIP terms pull the image toward the caption and the caption toward the image in CLIP space (each closure moves its own modality; the other is a fixed target). `image`: image only. `legacy`: the pre-fix constant embeddings (ledger B01). |
| `attack.clip_lambda_img` | 0.1 | Image-side λ_cross⁽⁰⁾ of every CLIP method: the term weight (`CLIP_fused_loss` / `CLIP_confidence_loss`), also the term's on/off gate (≤ 0 switches CLIP off on both sides). |
| `attack.clip_lambda_txt` | 0.01 | Text-side λ_cross⁽⁰⁾ (flat `CLIP_lambda_txt`); `same` = use the image-side value (pre-B37 behaviour). A larger text-side λ makes image and caption co-adapt (ledger B37; tuning record docs/EXPERIMENTS_v1.md §3.0). |
| `CLIP_text_tau` | `auto` | Temperature of the text-side surrogate; `auto` = 1/√(victim embedding dim). |
| `joint_shared_recon` | true | One reconstruction per modality, each owned by its own optimiser (B04/B05). |
| `set_seed` | 0 | The same seeded victim for every method (B32). |
| `deterministic` | true | Repeatable GPU kernels (B33); slower than cuDNN autotuning. |
| `norm_from_victim` | true | The attack de-normalises (clamp bounds, PNGs, CLIP input, PSNR) with the `Normalize` of the target dataset's own transform; false = `inversefed/consts.py` (ImageNet stats on COCO / Flickr, B02). |
| `metrics_pixel_space` | true | PSNR, SSIM, LPIPS, MSE all on the de-normalised `[0,1]` images; false = SSIM / LPIPS on normalised tensors (B03). |
| `project` | true | GIFD/ILO spherical projection of the latent (base floors; reaches the reconstructor since B36; owner: on). |
| `match_reachable_only` | true | Gradient matching, C_m and Q_m skip parameters the dummy input cannot reach (the BERT word table); false = pre-fix (B11, `docs/B11_UNREACHABLE_GRADIENT.md`). |
| `image_norm_from_input` | true | The `image_norm` / `group_lazy` priors are divided by the H·W of the image actually optimised (works for any dataset / image size); false = pre-fix `imsize_dict[dataset]²` (32² for the 224×224 unimodal CIFAR-100 client) (B12). |

**Early stopping (B38, on by default, joint runs only).** The text optimiser (per restart) stops when its gradient-matching loss plateaus — on the GAN path (CXGIA, GIFD-type) only once the image search has ended, so with the defaults the GAN text runs its full budget (a frozen text cost the CXGIA image 0.5 dB, `captures/phase2/b38_cmp`); the image runs its full budget (its plateau is only logged: its gains come at each GIFD layer's end-of-layer anneal and after IG's lr decays, `captures/phase2/b38_log`). For each side, the step where its confidence C_m first held ≥ θ is recorded with a snapshot. Results at both points: the run's usual entries plus a first entry `es_converged` (GAN path) or `joint_es_converged` (GAN-free), each with its own folder and Metrics columns, and `epoch_*/early_stop_<target>.json` (steps run, convergence step / layer, plateau steps, stop reason). `CLIP_convergence_threshold` still only logs.

| Key | Paper presets | Meaning |
|---|---|---|
| `early_stop` | `stop` | `stop` = monitor and stop the text at its plateau (GAN path: after the image search ends); `trace` = monitor and write the full per-step trace (match loss, C_m) to the json, never stop (for picking thresholds); `none` = the pre-B38 loops (legacy pin) |
| `early_stop_conf_img`, `early_stop_conf_txt` | 0.975, 0.995 | θ on C_img / C_txt (step-3 logging run, 1 target; C_img peaked at 0.982 there) |
| `early_stop_patience` | 50 | P: consecutive steps with C_m ≥ θ |
| `early_stop_window`, `early_stop_delta` | 1000, 0.01 | plateau = the best matching loss improved < δ (relative) over W steps |
| `early_stop_img_plateau` | false | true = the image also stops on its plateau (GAN path: before convergence the next layer, after it the image search ends and the text goes on alone); kept for study |
| `early_stop_gan_txt_plateau` | false | true = on the GAN path the text also stops while the image still moves (−32 % wall on CXGIA, image −0.5 dB on the one target measured) |

The text never gets more steps than the image loop has. `CLIP_confidence_schedule` must be `false | global_avg | global_min | modality_specific` and `CLIP_conf_shed_decay` `exponential | bell` (B10: anything else is refused).

Change one with `attack.flat.<key>=…` (e.g. `attack.flat.CLIP_grad_mode=image`). To rerun the **pre-fix** behaviour, add
`+attack.flat.CLIP_grad_mode=legacy`-style overrides for every key of `src/attack/constants.LEGACY_PINS`
(`attack.flat.CLIP_grad_mode=legacy attack.flat.joint_shared_recon=false attack.flat.deterministic=false
attack.flat.project=false attack.flat.norm_from_victim=false attack.flat.metrics_pixel_space=false attack.flat.match_reachable_only=false attack.flat.image_norm_from_input=false attack.flat.early_stop=none attack.flat.text_metrics=legacy attack.flat.text_convergence=legacy`; `project`: the committed `true` never reached the reconstructor before Phase 2, B36) plus
`attack.clip_lambda_img=0.01 attack.clip_lambda_txt=same` and the old seed (`attack.flat.set_seed=123` GAN-based, `null` GAN-free). The golden presets
carry those pins. Flat YAMLs run through the legacy shims get the new reconstructor defaults (`full`, shared recon,
deterministic) unless they set the keys.

DCBA = the 13-entry `steps:` list (uniform `[1000]*13` = no DCBA). The YAMLs carry commented lists for
`σ ∈ {3,5,7,9}` and several peak layers. A negative weight means "off".

## 2. Switching the victim model

`--model_name` in the wrapper (registered by importing `FedCola.src.models.mome`):

| Name | Paper name | Image path | Depth | Notes |
|---|---|---|---|---|
| `mome_small_patch16_depth6` | FedCola-d6 | ViT-S/16 | 6 | primary victim |
| `mome_small_patch16` | FedCola-d12 | ViT-S/16 | 12 | complexity study |
| `mome_small_patch16_depth2` | — | ViT-S/16 | 2 | |
| `mome_resnet{18,34,50}_small` | — | ResNet → tokens | 12 | hybrid |
| `mome_resnet18_small_nopos` | — | ResNet, no pos-emb | 12 | |
| `mome_resnet{18,34,50}_full` | — | full ResNet, image blocks bypassed | 12 (text) | |

`--seq_len` must match the dataset (10 for CIFAR-100 captions, 20 for COCO/Flickr; the `targets=` presets set it). The
dummy caption shape is read from the victim; a mismatch with the old dataset-name rule logs a B24 warning.

## 3. Loading trained weights

`--pretrained` loads ImageNet ViT-S/16 weights into the image path (and the shared final norm); the text path
is always randomly initialised. The attack never trains the victim (`skip_model_training: True`).

## 4. Key configs (flat YAML)

| Key | Typical | Notes |
|---|---|---|
| `model` | `FedCola_IMG_TXT` | client type: `FedCola_IMG` / `FedCola_TXT` / `FedCola_IMG_TXT` |
| `dataset` | `CIFAR100_MM`, `Coco`, `Flickr30k` | `_img` / `_txt` suffix = unimodal client |
| `img_indices` / `txt_indices` | `fedcola_img_block_img_emb` / `fedcola_txt_block_txt_emb` | MSGI subsets |
| `steps`, `lr_io` | 13-lists | DCBA budget / per-stage peak lr (GAN path). On the GAN path `img_lr` is **not used** (the image lr is `lr_io[layer]` with the `get_lr` schedule; logged as `[B06]`); `img_lr` applies only to GAN-free image optimisation |
| `img_max_iterations` / `txt_max_iterations` | — | GAN-free image budget / text budget |
| `restarts` | 4 | best restart chosen by gradient-match score |
| `total_variation`, `patch_prior`, `image_norm` | 1e-4, 1e-5, 1e-6 (floors) | image regularisers; every paper preset sets `image_norm: 0` (off, shared by all methods; B12, owner 2026-12-07) |
| `CLIP_*` | see §1 table | cross-modal term |
| `num_exp`, `target_id`, `target_id_increment` | 10, 10, 10 | targets = validation indices `10, 20, …` |
| `output_dir`, `exp_name` | — | run folder = `exp_name` + timestamp |
| `fast_closure` | `true` in paper presets | lean gradient matching, same terms (`src/attack/fast_match.py`); DEFAULT `false` = legacy closure body |
| `clip_cache` | `true` in paper presets | exact reuse of the caption's / the GAN image's CLIP embedding (`src/attack/clip_cache.py`); DEFAULT `false` |
| `cublas_workspace_pin` | `false` in paper presets | `true` (default) pins `CUBLAS_WORKSPACE_CONFIG=:4096:8` under `deterministic`; `false` keeps cuBLAS's default workspace (1.15–1.19× on the laptop, identical metrics) |
| `early_stop_gan_txt_plateau` | `true` in paper presets (owner 2026-12-11) | GAN path: the text stops at its own plateau while the image moves (B38). Fires only when a layer runs ≥ `early_stop_window` steps |
| `early_stop_window` | 500 in paper presets (owner 2026-12-12, X01) | B38 plateau window W; 500 so the GAN text stop can fire with the calibrated 615-step layers |
| `ys_screen` | `true` in paper presets (owner 2026-12-12) | BigGAN class, joint GAN path: before layer 0 every class is scored by the gradient-matching cost of its image from the restart's own z; restart r starts from its best class not taken by an earlier restart (`src/attack/class_init.py`). DEFAULT `false` = the uniform-blend start |
| `ys_screen_prob` | 0.5 | softmax mass the screened class starts with |
| `ys_lr` | 0.1 in paper presets (owner 2026-12-12) | > 0: the class logits get their own Adam group (peak lr, layer `get_lr` shape); DEFAULT 0 = one group with z (legacy). Layer-0 check: ≤ 0.1 keeps the screened class and the blend, ≥ 0.3 collapses to other one-hot classes |
| `ys_tau_end` | 1.0 (blend kept, owner 2026-12-12) | < 1: class softmax temperature annealed 1 → `ys_tau_end` over layer 0, so one class (not a blend) is frozen into layers 1+. The screened classes and the frozen class per restart go to `class_init_<target>.json` and `result.json` → `class_init` |

Speed settings and their measurements: `docs/reviews/speed_optimizations_PHASE2.md`; benchmark harness
`scripts/bench/bench_speed.py`.

## 5. Evaluation metrics and output files

| Metric | Column | Space (Phase 2 defaults) |
|---|---|---|
| PSNR | `*_psnr` | de-normalised, clamped `[0,1]`; de-normalised with the victim loader's own `Normalize` (B02: 0.5/0.5 on COCO / Flickr, was ImageNet stats) |
| SSIM | `*_ssim` | de-normalised, clamped `[0,1]` (B03 fix; legacy pin `metrics_pixel_space: false` = victim-normalised tensors) |
| LPIPS VGG / Alex | `*_lpips(vgg)`, `*_lpips(alex)` | de-normalised `[0,1]`, mapped to `[-1,1]` by LPIPS (`normalize=True`) (B03) |
| image MSE | `*_mse_i` | de-normalised |
| BLEU, ROUGE | `table_Metrics_Text.csv`: unprefixed = the last (reported) result entry; `<entry>_bleu`, `<entry>_rouge1` (rouge2, rougeL, rougeLsum) = every result entry (incl. `es_converged`) | the caption only: tokens between the first [CLS] and the first [SEP], special tokens dropped, on both sides (B16, `text_metrics: clean`; legacy pin `legacy` = the raw strings with [CLS] / [SEP] / [PAD], which scored an exact caption BLEU 0.35) |
| text convergence | `table_Metrics_Text.csv`: `length_infered`, `length_iter`, `inferred_length`, `true_length`, `perfect_match`, `perf_iter` | first text step at which the reported restart's caption had the true [CLS]..[SEP] length / equalled the ground truth (-1 = never); checked after every text step on both joint paths (B40, `text_convergence: reported`; legacy pin `legacy` = GAN-free only, the first restart to get there, every 50 iterations) |

**Report the `Best_first_12_layer_*` columns** for GIFD-based runs (owner decision D2).

| File | Location | Content |
|---|---|---|
| `table_Metrics.csv` | `epoch_0/` | one wide row per target, all result rows × metrics |
| `table_Metrics_Text.csv` | `epoch_0/` | BLEU / ROUGE (last entry + per entry) / text convergence per target |
| `<row>/<tid>_gen.png`, `<tid>_gen.txt` | `epoch_0/<row>/` | reconstruction |
| `<tid>_gt.png`, `<tid>_gt.txt` | `epoch_0/` | ground truth |
| `main.log`, `experiment_config_<ts>.yml` | run root | log, copy of the YAML |
| `legacy_config.yml`, `cli_args.json` | run root | byte copy of the `--config` consumed; parsed CLI flags |
| `config.yaml`, `config.txt` | run root (`run_attack.py` only) | resolved Hydra config; command + overrides to reproduce it |
| `target_selection.json` | run root | attacked dataset ids in order, per epoch / experiment |
| `runtime_report.json` | run root | status (`ok`/`error`/`interrupted`) + traceback, wall time, `set_seed` and victim `model_seed`, git commit, torch/CUDA, device, determinism flags — written even when the run crashes |

## 6. Data format

`--data_path ROOT/` (trailing slash). COCO: `ROOT/coco/{all_images/, annotations/captions_{train,val}2014.json,
annotations/instances_*.json, coco_{train,test}_ids.npy}`. Flickr30k: `ROOT/{train,test}.csv` (`|`-separated,
column ` comment`) and `ROOT/flickr30k_images/`. CIFAR-100: the YAML `data_path` (torchvision layout,
`N/A/cifar-100-python` locally). BigGAN weights: `./models/` (downloaded on first use).

COCO / Flickr30k subset (WSL or AWS, ~30 s): `python scripts/fetch_data_subset.py [--root DIR] [--num-images 128]
[--coco-instances]`, then `export CENSOR_DATA_ROOT=DIR/`. It downloads FedCola's split files (pinned upstream commit,
so `target_id` indexes the same test item as the full dataset) and only the images of the first `--num-images`
distinct test images (all their caption rows), then loads every covered index through the repo's loaders. The test
splits hold 5 captions per image on consecutive indices: `target_id_increment` must be a multiple of 5 for distinct
images (the committed 10 is); `ROOT/{coco,flickr30k}_subset.json` lists index → image → caption.
`--coco-instances` is needed only for `Coco_img` / `Coco_txt`.

## 7. Where the rest lives

| Need | Doc |
|---|---|
| Why the design is what it is | `MAIN_CONTEXT.md` |
| Status, bugs, layout | `ROADMAP.md` |
| Which runs make the paper | `EXPERIMENTS.md` |
